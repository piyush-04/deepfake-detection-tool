import os

p = 'scripts/preprocess_data.py'
with open(p, 'r') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if 'image = cv2.imread(img_path)' in line:
        indent = line[:line.find('image =')]
        new_lines.append(f'{indent}if not os.path.exists(img_path):\n')
        new_lines.append(f'{indent}    logger.error(f"FILE MISSING: {{img_path}}")\n')
        new_lines.append(f'{indent}    continue\n')
        new_lines.append(line)
        new_lines.append(f'{indent}if image is None:\n')
        new_lines.append(f'{indent}    logger.error(f"FAILED TO READ: {{img_path}}")\n')
        new_lines.append(f'{indent}    continue\n')
    else:
        new_lines.append(line)

with open(p, 'w') as f:
    f.writelines(new_lines)

print("Patch applied successfully.")
