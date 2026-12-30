import numpy as np

import os
import pickle
import traceback

text_files_names = [text_file_name for text_file_name in os.listdir('data/raw_data') if text_file_name.endswith('txt')]

INPUTS_DIR = 'data/inputs'
LABELS_DIR = 'data/labels'
os.makedirs(INPUTS_DIR, exist_ok=True)
os.makedirs(LABELS_DIR, exist_ok=True)

target_encoding = {
    'healthy': 0,
    'patient': 1
}

for text_file_idx, text_file_name in enumerate(text_files_names):
    with open(os.path.join('data', 'raw_data', text_file_name), "r") as text_file:
        try:
            all_th_numbers = []
            for text_line in text_file:
                text_line = text_line.strip()
                
                numbers = [float(number_str) for number_str in text_line.split('\t')]
                
                left_foot_rf = numbers[1: 9]
                left_foot_tf = numbers[17: 18]
                right_foot_rf = numbers[9: 17]
                right_foot_tf = numbers[18: 19]
                
                th_numbers = [left_foot_rf, left_foot_tf, right_foot_rf, right_foot_tf]
                
                all_th_numbers.append(th_numbers)
            
            target = 'healthy' if 'Co' in text_file_name else 'patient'
            target_number = target_encoding[target]
            
            with open(os.path.join(INPUTS_DIR, str(text_file_idx) + '.pkl'), "wb") as input_file:
                pickle.dump(all_th_numbers, input_file)
                
            with open(os.path.join(LABELS_DIR, str(text_file_idx) + '.pkl'), "wb") as label_file:
                pickle.dump(target_number, label_file)

        except Exception as e:
            traceback.print_exc()
            print(f'Error at file: {text_file_name}')