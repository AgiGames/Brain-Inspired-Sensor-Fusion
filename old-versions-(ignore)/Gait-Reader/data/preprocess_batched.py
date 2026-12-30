import numpy as np

import os
import pickle
import traceback

text_files_names = [text_file_name for text_file_name in os.listdir('data/raw_data') if text_file_name.endswith('txt')]

INPUTS_DIR = 'data/inputs_batched'
LABELS_DIR = 'data/labels_batched'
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
            for i, text_line in enumerate(text_file):
                if i % 50 != 0:
                    continue
                
                text_line = text_line.strip()
                
                numbers = np.array([float(number_str) for number_str in text_line.split('\t')], dtype=np.float32)
                # print(numbers.shape)
                
                # input_model = np.zeros((25, 1, 25), dtype=np.float32)
                # input_model[0:8, 0, 0] += numbers[1:9]
                # input_model[-1, 0, 0] += numbers[17:18]
                # input_model[0:8, 0, -1] += numbers[9:17]
                # input_model[-1, 0, -1] += numbers[18:19]
                
                all_th_numbers.append(numbers)
            
            target = 'healthy' if 'Co' in text_file_name else 'patient'
            target_number = target_encoding[target]
            
            with open(os.path.join(INPUTS_DIR, str(text_file_idx) + '.pkl'), "wb") as input_file:
                pickle.dump(np.array(all_th_numbers), input_file)
                
            with open(os.path.join(LABELS_DIR, str(text_file_idx) + '.pkl'), "wb") as label_file:
                pickle.dump(target_number, label_file)
                
            print(f'{text_file_idx + 1} / {len(text_files_names)}')

        except Exception as e:
            traceback.print_exc()
            print(f'Error at file: {text_file_name}')