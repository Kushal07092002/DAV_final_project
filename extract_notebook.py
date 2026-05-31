import json
import base64
import os

with open('Executed_Digital_Lifestyle_Analysis.ipynb', 'r', encoding='utf-8') as f:
    notebook = json.load(f)

if not os.path.exists('extracted_images'):
    os.makedirs('extracted_images')

markdown_content = []
image_counter = 1

for cell in notebook['cells']:
    if cell['cell_type'] == 'markdown':
        markdown_content.append(''.join(cell['source']))
    elif cell['cell_type'] == 'code':
        # Add a snippet of code
        source = ''.join(cell['source'])
        if source.strip():
            markdown_content.append(f"```python\n{source}\n```")
        
        for output in cell.get('outputs', []):
            if 'data' in output:
                if 'image/png' in output['data']:
                    img_data = output['data']['image/png']
                    img_path = f'extracted_images/image_{image_counter}.png'
                    with open(img_path, 'wb') as img_file:
                        img_file.write(base64.b64decode(img_data))
                    markdown_content.append(f"![Image_{image_counter}]({img_path})")
                    image_counter += 1
                elif 'text/plain' in output['data']:
                    text_out = ''.join(output['data']['text/plain'])
                    markdown_content.append(f"Output:\n```\n{text_out}\n```")

with open('extracted_notebook_content.md', 'w', encoding='utf-8') as f:
    f.write('\n\n'.join(markdown_content))

print(f"Extracted {image_counter-1} images. Written content to extracted_notebook_content.md")
