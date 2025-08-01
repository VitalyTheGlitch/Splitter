import mido
import pretty_midi
import numpy as np
import os

class MIDIHandler:
    def __init__(self, midi_path=None):
        self.midi_path = midi_path
        self.midi_file = None
        self.pretty_midi = None
        
        if midi_path:
            self.load_midi(midi_path)
    
    def load_midi(self, midi_path):
        self.midi_path = midi_path

        try:
            self.midi_file = mido.MidiFile(midi_path)
            self.pretty_midi = pretty_midi.PrettyMIDI(midi_path)
        except Exception as e:
            raise ValueError(f'Ошибка при загрузке MIDI файла: {e}')
    
    def get_basic_info(self):
        if not self.midi_file:
            raise ValueError('MIDI файл не загружен')
        
        info = {
            'format': self.midi_file.type,
            'tracks_count': len(self.midi_file.tracks),
            'ticks_per_beat': self.midi_file.ticks_per_beat,
            'duration': self.pretty_midi.get_end_time(),
            'tempo': self._get_tempo(),
            'time_signature': self._get_time_signature()
        }
        
        return info
    
    def _get_tempo(self):
        tempo_changes = self.pretty_midi.get_tempo_changes()

        if len(tempo_changes[1]) > 0:
            return tempo_changes[1][0]

        return 120.0
    
    def _get_time_signature(self):
        for track in self.midi_file.tracks:
            for msg in track:
                if msg.type == 'time_signature':
                    return (msg.numerator, msg.denominator)

        return (4, 4)
    
    def get_track_info(self):
        if not self.midi_file:
            raise ValueError('MIDI файл не загружен')
        
        tracks_info = []
        
        for i, track in enumerate(self.midi_file.tracks):
            message_types = {}
            channels = set()
            
            for msg in track:
                msg_type = msg.type

                if msg_type not in message_types:
                    message_types[msg_type] = 0

                message_types[msg_type] += 1
                
                if hasattr(msg, 'channel'):
                    channels.add(msg.channel)
            
            track_info = {
                'index': i,
                'name': track.name if hasattr(track, 'name') else f'Track {i}',
                'message_types': message_types,
                'channels': sorted(list(channels))
            }
            
            tracks_info.append(track_info)
        
        return tracks_info
    
    def get_instrument_info(self):
        if not self.pretty_midi:
            raise ValueError('MIDI файл не загружен')
        
        instruments_info = []
        
        for i, instrument in enumerate(self.pretty_midi.instruments):
            if len(instrument.notes) > 0:
                min_pitch = min(note.pitch for note in instrument.notes)
                max_pitch = max(note.pitch for note in instrument.notes)
                pitch_range = (min_pitch, max_pitch)
                start_times = [note.start for note in instrument.notes]
                end_times = [note.end for note in instrument.notes]
                time_range = (min(start_times), max(end_times))

            else:
                pitch_range = (0, 0)
                time_range = (0, 0)
            
            instrument_info = {
                'index': i,
                'name': instrument.name if instrument.name else f'Instrument {i}',
                'program': instrument.program,
                'is_drum': instrument.is_drum,
                'notes_count': len(instrument.notes),
                'pitch_range': pitch_range,
                'time_range': time_range
            }
            
            instruments_info.append(instrument_info)
        
        return instruments_info
    
    def extract_notes(self):
        if not self.pretty_midi:
            raise ValueError('MIDI файл не загружен')
        
        all_notes = []
        
        for instrument_idx, instrument in enumerate(self.pretty_midi.instruments):
            for note in instrument.notes:
                note_info = {
                    'start': note.start,
                    'end': note.end,
                    'pitch': note.pitch,
                    'velocity': note.velocity,
                    'duration': note.end - note.start,
                    'instrument_idx': instrument_idx,
                    'instrument_program': instrument.program,
                    'is_drum': instrument.is_drum
                }
                all_notes.append(note_info)
        
        all_notes.sort(key=lambda x: x['start'])
        
        return all_notes
    
    def create_midi_from_notes(self, notes_by_instrument, output_path, instrument_programs=None):
        if not self.pretty_midi:
            raise ValueError('MIDI файл не загружен')
        
        new_midi = pretty_midi.PrettyMIDI(
            resolution=self.pretty_midi.resolution, 
            initial_tempo=self._get_tempo()
        )
        
        if instrument_programs is None:
            instrument_programs = {
                0: 0,
                1: 40
            }
        
        for instrument_id, notes_list in notes_by_instrument.items():
            program = instrument_programs.get(instrument_id, 0)
            instrument = pretty_midi.Instrument(
                program=program, 
                name=f'Instrument {instrument_id}'
            )
            
            for note_data in notes_list:
                note = pretty_midi.Note(
                    velocity=int(note_data['velocity']),
                    pitch=int(note_data['pitch']),
                    start=note_data['start'],
                    end=note_data['end']
                )
                instrument.notes.append(note)
            
            new_midi.instruments.append(instrument)
        
        new_midi.write(output_path)
    
    def create_separate_midi_files(self, notes_by_instrument, output_dir, base_name, instrument_programs=None):
        if not self.pretty_midi:
            raise ValueError('MIDI файл не загружен')
        
        if instrument_programs is None:
            instrument_programs = {
                0: 0,
                1: 40
            }
        
        output_files = []
        
        for instrument_id, notes_list in notes_by_instrument.items():
            program = instrument_programs.get(instrument_id, 0)
            instrument_midi = pretty_midi.PrettyMIDI(
                resolution=self.pretty_midi.resolution, 
                initial_tempo=self._get_tempo()
            )
            
            instrument = pretty_midi.Instrument(
                program=program, 
                name=f'Instrument {instrument_id}'
            )
            
            for note_data in notes_list:
                note = pretty_midi.Note(
                    velocity=int(note_data['velocity']),
                    pitch=int(note_data['pitch']),
                    start=note_data['start'],
                    end=note_data['end']
                )
                instrument.notes.append(note)
            
            instrument_midi.instruments.append(instrument)
            
            instrument_name = self._get_instrument_name(program)
            file_name = f'{base_name}_{instrument_name}_{instrument_id}.mid'
            file_path = os.path.join(output_dir, file_name)
            
            instrument_midi.write(file_path)
            output_files.append(file_path)
        
        return output_files
    
    def _get_instrument_name(self, program):
        instrument_names = {
            0: 'piano',
            1: 'piano',
            2: 'piano',
            3: 'piano',
            4: 'piano',
            5: 'piano',
            6: 'piano',
            7: 'piano',
            8: 'chromatic_percussion',
            24: 'guitar',
            25: 'guitar',
            40: 'violin',
            41: 'viola',
            42: 'cello',
            43: 'contrabass',
            56: 'trumpet',
            57: 'trombone',
            60: 'french_horn',
            61: 'brass',
            73: 'flute',
            74: 'recorder'
        }
        
        return instrument_names.get(program, f'instrument_{program}')
