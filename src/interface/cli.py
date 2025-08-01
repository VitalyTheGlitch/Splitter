import os
import sys
import json
import logging
import argparse
from ..core.midi_handler import MIDIHandler
from ..core.audio_handler import AudioHandler
from ..analyzers.feature_extractor import FeatureExtractor
from ..classifiers.kmeans_classifier import KMeansClassifier
from ..classifiers.heuristic_classifier import HeuristicClassifier

class MIDISeparatorCLI:
    def __init__(self):
        self.parser = self._create_parser()
        self.logger = self._setup_logger()
    
    def _create_parser(self):
        parser = argparse.ArgumentParser(
            description='Splitter - программа для разделения MIDI-файлов по инструментам',
            formatter_class=argparse.RawDescriptionHelpFormatter
        )
        parser.add_argument('midi_file', help='Путь к MIDI-файлу для разделения')
        parser.add_argument('--audio-file', '-a', help='Путь к аудио-файлу (опционально)')
        parser.add_argument('--instruments', '-i', type=int, 
                           help='Количество инструментов для разделения (автоопределение, если не указано)')
        parser.add_argument('--method', '-m', choices=['kmeans', 'heuristic', 'ensemble'], default='kmeans',
                           help='Метод разделения инструментов (по умолчанию: kmeans)')
        parser.add_argument('--separate-files', '-s', action='store_true',
                           help='Создать отдельные файлы для каждого инструмента')
        parser.add_argument('--output-dir', '-o', default='output',
                           help='Директория для выходных файлов (по умолчанию: output)')
        parser.add_argument('--visualize', '-v', action='store_true',
                           help='Создать визуализации')
        parser.add_argument('--validate', action='store_true',
                           help='Выполнить валидацию (требуется аудио-файл)')
        parser.add_argument('--config', '-c', help='Путь к конфигурационному файлу')
        parser.add_argument('--batch', '-b', help='Путь к файлу со списком файлов для пакетной обработки')
        parser.add_argument('--verbose', action='store_true', help='Подробный вывод')
        parser.add_argument('--debug', action='store_true', help='Режим отладки')
        
        return parser
    
    def _setup_logger(self):
        logger = logging.getLogger('midi_separator')
        logger.setLevel(logging.INFO)
        
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        
        logger.addHandler(console_handler)
        
        return logger
    
    def parse_args(self, args=None):
        return self.parser.parse_args(args)
    
    def load_config(self, config_path):
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)

            return config
        except Exception as e:
            self.logger.error(f'Ошибка при загрузке конфигурации: {e}')

            return {}
    
    def load_batch_file(self, batch_path):
        try:
            with open(batch_path, 'r') as f:
                if batch_path.endswith('.json'):
                    batch_list = json.load(f)

                else:
                    batch_list = []

                    for line in f:
                        line = line.strip()

                        if line and not line.startswith('#'):
                            batch_list.append({'midi_file': line})

            return batch_list
        except Exception as e:
            self.logger.error(f'Ошибка при загрузке списка файлов: {e}')


            return []
    
    def process_file(self, midi_path, audio_path=None, output_dir='output', n_instruments=None,
                    method='kmeans', separate_files=False, visualize=False, validate=False, config=None):
        os.makedirs(output_dir, exist_ok=True)
        
        midi_handler = MIDIHandler(midi_path)
        audio_handler = AudioHandler(audio_path) if audio_path else None
        
        feature_extractor = FeatureExtractor(midi_handler, audio_handler)
        
        viz_dir = os.path.join(output_dir, 'visualizations') if visualize else None
        
        if viz_dir:
            os.makedirs(viz_dir, exist_ok=True)
        
        self.logger.info(f'Извлечение признаков из файла {midi_path}')
        
        notes_with_features = feature_extractor.extract_combined_features(viz_dir)
        
        features = feature_extractor.prepare_features_for_clustering(notes_with_features)
        
        feature_names = ['pitch', 'velocity', 'duration']
        
        if 'centroid' in notes_with_features[0]:
            feature_names.extend(['centroid', 'contrast', 'rolloff'])
        
        if method == 'kmeans':
            classifier = KMeansClassifier(n_instruments)

        elif method == 'heuristic':
            classifier = HeuristicClassifier(n_instruments)

            if isinstance(classifier, HeuristicClassifier):
                classifier.set_feature_indices(feature_names)

        else:
            self.logger.warning('Ансамблевый классификатор не реализован, используется KMeans')
            
            classifier = KMeansClassifier(n_instruments)
        
        self.logger.info(f'Классификация нот методом {method}')

        labels = classifier.fit_predict(features)
        
        notes_with_labels = classifier.assign_labels_to_notes(notes_with_features, labels)
        
        notes_by_instrument = classifier.group_notes_by_instrument(notes_with_labels)
        
        if visualize:
            self.logger.info('Создание визуализаций')
            
            if method == 'kmeans' and isinstance(classifier, KMeansClassifier):
                classifier.visualize_clusters(features, labels, feature_names, viz_dir)
            
            elif method == 'heuristic' and isinstance(classifier, HeuristicClassifier):
                classifier.visualize_rules(features, labels, feature_names, viz_dir)
        
        midi_basename = os.path.splitext(os.path.basename(midi_path))[0]
        output_midi_path = os.path.join(output_dir, f'{midi_basename}_separated.mid')
        
        self.logger.info(f'Создание MIDI-файла с разделенными инструментами: {output_midi_path}')
        
        midi_handler.create_midi_from_notes(notes_by_instrument, output_midi_path)
        
        separate_files_paths = []

        if separate_files:
            self.logger.info('Создание отдельных файлов для каждого инструмента')
            
            separate_files_paths = midi_handler.create_separate_midi_files(
                notes_by_instrument, output_dir, midi_basename
            )
        
        validation_results = None

        if validate and audio_handler:
            self.logger.info('Выполнение валидации')
            
            validation_results = {'status': 'not_implemented'}
        
        results = {
            'input_midi': midi_path,
            'input_audio': audio_path,
            'output_midi': output_midi_path,
            'separate_files': separate_files_paths,
            'instruments_count': len(notes_by_instrument),
            'notes_count': {instrument: len(notes) for instrument, notes in notes_by_instrument.items()},
            'instrument_mapping': classifier.get_instrument_mapping(),
            'method': method,
            'validation': validation_results
        }
        
        return results
    
    def process_batch(self, batch_list, args):
        results = []
        
        for i, item in enumerate(batch_list):
            midi_path = item.get('midi_file')
            audio_path = item.get('audio_file')
            
            if not midi_path or not os.path.exists(midi_path):
                self.logger.error(f'Файл не найден: {midi_path}')

                continue
            
            file_basename = os.path.splitext(os.path.basename(midi_path))[0]
            file_output_dir = os.path.join(args.output_dir, file_basename)
            
            self.logger.info(f'Обработка файла {i+1}/{len(batch_list)}: {midi_path}')
            
            try:
                result = self.process_file(
                    midi_path=midi_path,
                    audio_path=audio_path,
                    output_dir=file_output_dir,
                    n_instruments=args.instruments,
                    method=args.method,
                    separate_files=args.separate_files,
                    visualize=args.visualize,
                    validate=args.validate and audio_path is not None,
                    config=None
                )
                results.append(result)
            except Exception as e:
                self.logger.error(f'Ошибка при обработке файла {midi_path}: {e}')
                
                if args.debug:
                    import traceback
                    
                    traceback.print_exc()
        
        return results
    
    def run(self, args=None):
        args = self.parse_args(args)
        
        if args.verbose:
            self.logger.setLevel(logging.INFO)

        if args.debug:
            self.logger.setLevel(logging.DEBUG)
        
        config = {}

        if args.config:
            config = self.load_config(args.config)
        
        try:
            if args.batch:
                batch_list = self.load_batch_file(args.batch)

                if not batch_list:
                    self.logger.error('Список файлов для пакетной обработки пуст')
                    
                    return 1
                
                results = self.process_batch(batch_list, args)
                
                results_path = os.path.join(args.output_dir, 'batch_results.json')
                
                with open(results_path, 'w') as f:
                    json.dump(results, f, indent=2)
                
                self.logger.info(f'Обработано {len(results)} файлов. Результаты сохранены в {results_path}')
            
            else:
                if not os.path.exists(args.midi_file):
                    self.logger.error(f'Файл не найден: {args.midi_file}')

                    return 1
                
                result = self.process_file(
                    midi_path=args.midi_file,
                    audio_path=args.audio_file,
                    output_dir=args.output_dir,
                    n_instruments=args.instruments,
                    method=args.method,
                    separate_files=args.separate_files,
                    visualize=args.visualize,
                    validate=args.validate and args.audio_file is not None,
                    config=config
                )
                
                results_path = os.path.join(args.output_dir, 'results.json')
                
                with open(results_path, 'w') as f:
                    json.dump(result, f, indent=2)
                
                self.logger.info(f'Обработка завершена. Результаты сохранены в {results_path}')
            
            return 0
        
        except Exception as e:
            self.logger.error(f'Ошибка при выполнении программы: {e}')
            
            if args.debug:
                import traceback

                traceback.print_exc()

            return 1


def main():
    cli = MIDISeparatorCLI()
    sys.exit(cli.run())


if __name__ == '__main__':
    main()
