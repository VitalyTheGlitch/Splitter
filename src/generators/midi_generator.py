import pretty_midi
import numpy as np
import os

class MIDIGenerator:
    def __init__(self, resolution=480, tempo=120.0):
        self.resolution = resolution
        self.tempo = tempo
    
    def create_midi_from_notes(self, notes_by_instrument, instrument_programs=None):
        midi = pretty_midi.PrettyMIDI(resolution=self.resolution, initial_tempo=self.tempo)
        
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
            
            midi.instruments.append(instrument)
        
        return midi
    
    def save_midi(self, midi, output_path):
        midi.write(output_path)
    
    def create_and_save_midi(self, notes_by_instrument, output_path, instrument_programs=None):
        midi = self.create_midi_from_notes(notes_by_instrument, instrument_programs)
        
        self.save_midi(midi, output_path)
    
    def create_separate_midi_files(self, notes_by_instrument, output_dir, base_name, instrument_programs=None):
        if instrument_programs is None:
            instrument_programs = {
                0: 0,
                1: 40
            }
        
        output_files = []
        
        for instrument_id, notes_list in notes_by_instrument.items():
            program = instrument_programs.get(instrument_id, 0)
            instrument_midi = pretty_midi.PrettyMIDI(
                resolution=self.resolution, 
                initial_tempo=self.tempo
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
