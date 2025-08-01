import os
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from ..core.midi_handler import MIDIHandler
from ..core.audio_handler import AudioHandler
from ..analyzers.feature_extractor import FeatureExtractor
from ..classifiers.kmeans_classifier import KMeansClassifier
from ..classifiers.heuristic_classifier import HeuristicClassifier

class BatchProcessor:
    def __init__(self, output_dir='output', max_workers=None):
        self.output_dir = output_dir
        self.max_workers = max_workers
        self.logger = logging.getLogger('midi_separator.batch')
    
    def process_batch(self, batch_list, n_instruments=None, method='kmeans', separate_files=False, visualize=False, validate=False, parallel=False):
        results = []
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        if parallel and self.max_workers is not None and self.max_workers > 1:
            self.logger.info(f'Запуск параллельной обработки с {self.max_workers} процессами')
            
            with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
                futures = []
                
                for item in batch_list:
                    midi_path = item.get('midi_file')
                    audio_path = item.get('audio_file')
                    
                    if not midi_path or not os.path.exists(midi_path):
                        self.logger.error(f'Файл не найден: {midi_path}')

                        continue
                    
                    file_basename = os.path.splitext(os.path.basename(midi_path))[0]
                    file_output_dir = os.path.join(self.output_dir, file_basename)
                    
                    future = executor.submit(
                        self._process_single_file,
                        midi_path=midi_path,
                        audio_path=audio_path,
                        output_dir=file_output_dir,
                        n_instruments=n_instruments,
                        method=method,
                        separate_files=separate_files,
                        visualize=visualize,
                        validate=validate and audio_path is not None
                    )

                    futures.append((future, midi_path))
                
                for future, midi_path in futures:
                    try:
                        result = future.result()
                        results.append(result)

                        self.logger.info(f'Обработка файла {midi_path} завершена')
                    except Exception as e:
                        self.logger.error(f'Ошибка при обработке файла {midi_path}: {e}')
        
        else:
            for i, item in enumerate(batch_list):
                midi_path = item.get('midi_file')
                audio_path = item.get('audio_file')
                
                if not midi_path or not os.path.exists(midi_path):
                    self.logger.error(f'Файл не найден: {midi_path}')

                    continue
                
                file_basename = os.path.splitext(os.path.basename(midi_path))[0]
                file_output_dir = os.path.join(self.output_dir, file_basename)
                
                self.logger.info(f'Обработка файла {i+1}/{len(batch_list)}: {midi_path}')
                
                try:
                    result = self._process_single_file(
                        midi_path=midi_path,
                        audio_path=audio_path,
                        output_dir=file_output_dir,
                        n_instruments=n_instruments,
                        method=method,
                        separate_files=separate_files,
                        visualize=visualize,
                        validate=validate and audio_path is not None
                    )
                    results.append(result)
                except Exception as e:
                    self.logger.error(f'Ошибка при обработке файла {midi_path}: {e}')
        
        results_path = os.path.join(self.output_dir, 'batch_results.json')
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info(f'Обработано {len(results)} файлов. Результаты сохранены в {results_path}')
        
        return results
    
    def _process_single_file(self, midi_path, audio_path=None, output_dir='output', n_instruments=None, method='kmeans', separate_files=False, visualize=False, validate=False):
        os.makedirs(output_dir, exist_ok=True)
        
        start_time = time.time()
        
        midi_handler = MIDIHandler(midi_path)
        audio_handler = AudioHandler(audio_path) if audio_path else None
        
        feature_extractor = FeatureExtractor(midi_handler, audio_handler)
        
        viz_dir = os.path.join(output_dir, 'visualizations') if visualize else None
        
        if viz_dir:
            os.makedirs(viz_dir, exist_ok=True)
        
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
            classifier = KMeansClassifier(n_instruments)
        
        labels = classifier.fit_predict(features)
        
        notes_with_labels = classifier.assign_labels_to_notes(notes_with_features, labels)
        
        notes_by_instrument = classifier.group_notes_by_instrument(notes_with_labels)
        
        if visualize:
            if method == 'kmeans' and isinstance(classifier, KMeansClassifier):
                classifier.visualize_clusters(features, labels, feature_names, viz_dir)
            
            elif method == 'heuristic' and isinstance(classifier, HeuristicClassifier):
                classifier.visualize_rules(features, labels, feature_names, viz_dir)
        
        midi_basename = os.path.splitext(os.path.basename(midi_path))[0]
        output_midi_path = os.path.join(output_dir, f'{midi_basename}_separated.mid')
        
        midi_handler.create_midi_from_notes(notes_by_instrument, output_midi_path)
        
        separate_files_paths = []

        if separate_files:
            separate_files_paths = midi_handler.create_separate_midi_files(
                notes_by_instrument, output_dir, midi_basename
            )
        
        validation_results = None

        if validate and audio_handler:
            try:
                midi_audio = audio_handler.synthesize_midi(output_midi_path)
                comparison = audio_handler.compare_audio_signals(audio_handler.y, midi_audio)
                
                validation_results = {
                    'correlation': comparison['correlation'],
                    'mse': comparison['mse'],
                    'snr': comparison['snr']
                }
            except Exception as e:
                validation_results = {'error': str(e)}
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        results = {
            'input_midi': midi_path,
            'input_audio': audio_path,
            'output_midi': output_midi_path,
            'separate_files': separate_files_paths,
            'instruments_count': len(notes_by_instrument),
            'notes_count': {instrument: len(notes) for instrument, notes in notes_by_instrument.items()},
            'instrument_mapping': classifier.get_instrument_mapping(),
            'method': method,
            'processing_time': processing_time,
            'validation': validation_results
        }
        
        results_path = os.path.join(output_dir, 'results.json')

        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        return results
