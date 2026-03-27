from PIL import Image, ImageDraw
import torch

def crop_and_draw(image_path, box):
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"无法读取图片: {image_path}, 错误: {e}")
        return None, None
    
    xmin, ymin, xmax, ymax = box
    image_global = image.copy()
    draw = ImageDraw.Draw(image_global)
    draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=5)    
    width, height = image.size
    crop_box = (max(0, xmin), max(0, ymin), min(width, xmax), min(height, ymax))
    image_local = image.crop(crop_box)
    
    return image_global, image_local

def draw_red_bbox_on_image(img: Image.Image, bbox_xyxy, width: int = 6):
    xmin, ymin, xmax, ymax = bbox_xyxy
    out = img.copy()
    draw = ImageDraw.Draw(out)

    W, H = out.size
    x1 = max(0, min(W - 1, int(round(float(xmin)))))
    y1 = max(0, min(H - 1, int(round(float(ymin)))))
    x2 = max(0, min(W - 1, int(round(float(xmax)))))
    y2 = max(0, min(H - 1, int(round(float(ymax)))))

    for i in range(width):
        draw.rectangle([x1 - i, y1 - i, x2 + i, y2 + i], outline=(255, 0, 0), width=1)
    return out

def bbox_xyxy_to_patch_mask_xyxy(bbox_xyxy, image_size_wh, grid_h, grid_w, device):
    xmin, ymin, xmax, ymax = bbox_xyxy
    W, H = image_size_wh
    
    x1 = max(0.0, min(1.0, float(xmin) / float(W)))
    y1 = max(0.0, min(1.0, float(ymin) / float(H)))
    x2 = max(0.0, min(1.0, float(xmax) / float(W)))
    y2 = max(0.0, min(1.0, float(ymax) / float(H)))

    col_min = int(x1 * grid_w)
    col_max = int(x2 * grid_w)
    row_min = int(y1 * grid_h)
    row_max = int(y2 * grid_h)

    # 别越界 27 * 27 
    col_max = max(col_max, col_min + 1)
    row_max = max(row_max, row_min + 1)

    col_min = max(0, min(grid_w - 1, col_min))
    row_min = max(0, min(grid_h - 1, row_min))
    col_max = max(1, min(grid_w, col_max))
    row_max = max(1, min(grid_h, row_max))

    mask2d = torch.zeros((grid_h, grid_w), device=device, dtype=torch.bool)
    mask2d[row_min:row_max, col_min:col_max] = True
    return mask2d.flatten()
