import os
import json
import logging

logger = logging.getLogger('midi_separator.utils')


def setup_logging(verbose=False, debug=False):
    logger = logging.getLogger('midi_separator')
    
    if debug:
        logger.setLevel(logging.DEBUG)

    elif verbose:
        logger.setLevel(logging.INFO)

    else:
        logger.setLevel(logging.WARNING)
    
    if logger.handlers:
        return logger
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG if debug else logging.INFO if verbose else logging.WARNING)
    
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    
    logger.addHandler(console_handler)
    
    return logger


def save_json(data, file_path):
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f'Данные сохранены в {file_path}')
    except Exception as e:
        logger.error(f'Ошибка при сохранении данных в {file_path}: {e}')


def load_json(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        logger.info(f'Данные загружены из {file_path}')

        return data
    except Exception as e:
        logger.error(f'Ошибка при загрузке данных из {file_path}: {e}')

        return {}


def ensure_dir(directory):
    if not os.path.exists(directory):
        try:
            os.makedirs(directory)

            logger.info(f'Создана директория {directory}')

        except Exception as e:
            logger.error(f'Ошибка при создании директории {directory}: {e}')


def get_file_extension(file_path):
    return os.path.splitext(file_path)[1].lower()


def is_midi_file(file_path):
    return get_file_extension(file_path) in ['.mid', '.midi']


def is_audio_file(file_path):
    return get_file_extension(file_path) in ['.mp3', '.wav', '.flac', '.ogg', '.m4a']


def find_files_by_extension(directory, extensions):
    found_files = []
    
    for root, _, files in os.walk(directory):
        for file in files:
            if any(file.lower().endswith(ext) for ext in extensions):
                found_files.append(os.path.join(root, file))
    
    return found_files


def find_midi_files(directory):
    return find_files_by_extension(directory, ['.mid', '.midi'])


def find_audio_files(directory):
    return find_files_by_extension(directory, ['.mp3', '.wav', '.flac', '.ogg', '.m4a'])


def match_midi_and_audio(midi_files, audio_files):
    matched_files = []
    
    for midi_file in midi_files:
        midi_basename = os.path.splitext(os.path.basename(midi_file))[0]
        
        matching_audio = None
        for audio_file in audio_files:
            audio_basename = os.path.splitext(os.path.basename(audio_file))[0]
            
            if audio_basename == midi_basename:
                matching_audio = audio_file

                break
        
        matched_files.append({
            'midi_file': midi_file,
            'audio_file': matching_audio
        })
    
    return matched_files
