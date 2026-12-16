from PIL import Image
from rembg import remove


def rembg_pred(input_path, output_path):
    image = Image.open(input_path).convert('RGB')
    remove(image).save(output_path)
    return output_path
