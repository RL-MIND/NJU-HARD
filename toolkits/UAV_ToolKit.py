import os
import codecs
import numpy as np
import cv2
import copy
from pathlib import Path
import re

def custombasename(path):
    # e.g. "/a/b/P0001.png" -> "P0001"
    return os.path.splitext(os.path.basename(path))[0]

def list_images(image_dir, exts=(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
    image_dir = Path(image_dir)
    files = []
    for p in image_dir.iterdir():
        if p.is_file() and p.suffix.lower() in exts:
            files.append(str(p))
    return files
class splitbase_yolo():
    def __init__(self,
                 basepath,
                 outpath,
                 code='utf-8',
                 gap=60,
                 subsize=624,
                 thresh=0.8,
                 ext='.jpg'):
        """
        basepath/
          images/*.jpg
          labelTxt/*.txt   (YOLO: classid xc yc w h, all normalized)
        outpath/
          images/*.jpg
          labelTxt/*.txt   (same YOLO format, normalized w.r.t patch size)
        """
        self.basepath = basepath
        self.outpath = outpath
        self.code = code
        self.gap = gap
        self.subsize = subsize
        self.slide = self.subsize - self.gap
        self.thresh = thresh
        self.imagepath = os.path.join(self.basepath, 'images')
        self.labelpath = os.path.join(self.basepath, 'labelTxt')
        self.outimagepath = os.path.join(self.outpath, 'images')
        self.outlabelpath = os.path.join(self.outpath, 'labelTxt')
        self.ext = ext


        os.makedirs(self.outimagepath, exist_ok=True)
        os.makedirs(self.outlabelpath, exist_ok=True)
    

    # -------------------------
    # YOLO parsing & conversion
    # -------------------------
    def parse_yolo_txt(self, txt_path):
        """
        Read YOLO labels: classid xc yc w h (normalized)
        Return list of dict: {'cls': int, 'xc': float, 'yc': float, 'w': float, 'h': float}
        """
        objs = []
        if not os.path.exists(txt_path):
            return objs
        with codecs.open(txt_path, 'r', self.code) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
                objs.append({'cls': cls, 'xc': xc, 'yc': yc, 'w': bw, 'h': bh})
        return objs
    
    def resolve_label_path(self, image_name):
        direct = os.path.join(self.labelpath, image_name + '.txt')
        if os.path.exists(direct):
            return direct

        m = re.search(r'(\d+)$', image_name)
        if m:
            idx = int(m.group(1))

            padded = os.path.join(self.labelpath, f"{idx:08d}.txt")
            if os.path.exists(padded):
                return padded

            numeric = os.path.join(self.labelpath, f"{idx}.txt")
            if os.path.exists(numeric):
                return numeric

        return direct


    def yolo_norm_to_abs_xyxy(self, obj, img_w, img_h):
        """
        YOLO normalized -> absolute xyxy in original image coordinates
        """
        xc = obj['xc'] * img_w
        yc = obj['yc'] * img_h
        bw = obj['w'] * img_w
        bh = obj['h'] * img_h
        x1 = xc - bw / 2.0
        y1 = yc - bh / 2.0
        x2 = xc + bw / 2.0
        y2 = yc + bh / 2.0
        return x1, y1, x2, y2

    def abs_xyxy_to_yolo_norm(self, x1, y1, x2, y2, patch_w, patch_h):
        """
        absolute xyxy (in patch coordinate) -> YOLO normalized in patch
        """
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        xc = x1 + bw / 2.0
        yc = y1 + bh / 2.0
        # normalize
        return xc / patch_w, yc / patch_h, bw / patch_w, bh / patch_h

    # -------------------------
    # geometry: intersection and ratio
    # -------------------------
    def intersect_xyxy(self, box, rect):
        """
        box: (x1,y1,x2,y2) in original image coordinates
        rect: (rx1,ry1,rx2,ry2) in original image coordinates
        return intersection box (ix1,iy1,ix2,iy2) and area
        """
        x1, y1, x2, y2 = box
        rx1, ry1, rx2, ry2 = rect
        ix1 = max(x1, rx1)
        iy1 = max(y1, ry1)
        ix2 = min(x2, rx2)
        iy2 = min(y2, ry2)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        return (ix1, iy1, ix2, iy2), iw * ih

    def saveimagepatches(self, img, subimgname, left, up, patch_w, patch_h):
        subimg = copy.deepcopy(img[up: up + patch_h, left: left + patch_w])
        outdir = os.path.join(self.outimagepath, subimgname + self.ext)
        cv2.imwrite(outdir, subimg)

    def savepatches(self, resizeimg, objects_abs, subimgname, left, up, patch_w, patch_h):
        """
        objects_abs: list of dict with absolute xyxy in resized image coords
            {'cls': int, 'x1':float,'y1':float,'x2':float,'y2':float}
        """
        outtxt = os.path.join(self.outlabelpath, subimgname + '.txt')

        # patch rectangle in resized image coordinate
        rx1, ry1 = float(left), float(up)
        rx2, ry2 = float(left + patch_w), float(up + patch_h)
        patch_rect = (rx1, ry1, rx2, ry2)

        with codecs.open(outtxt, 'w', self.code) as f_out:
            for obj in objects_abs:
                cls = obj['cls']
                box = (obj['x1'], obj['y1'], obj['x2'], obj['y2'])

                bw = max(0.0, box[2] - box[0])
                bh = max(0.0, box[3] - box[1])
                orig_area = bw * bh
                if orig_area <= 0:
                    continue

                inter_box, inter_area = self.intersect_xyxy(box, patch_rect)
                if inter_area <= 0:
                    continue

                half_iou = inter_area / orig_area

                # keep only if remaining ratio >= thresh
                if half_iou < self.thresh:
                    continue

                # convert intersection box into patch-local coords
                ix1, iy1, ix2, iy2 = inter_box
                px1 = ix1 - rx1
                py1 = iy1 - ry1
                px2 = ix2 - rx1
                py2 = iy2 - ry1

                # safety clamp to [0, patch_w/h]
                px1 = min(max(px1, 0.0), patch_w)
                py1 = min(max(py1, 0.0), patch_h)
                px2 = min(max(px2, 0.0), patch_w)
                py2 = min(max(py2, 0.0), patch_h)

                # write as YOLO normalized in patch
                xc, yc, w, h = self.abs_xyxy_to_yolo_norm(px1, py1, px2, py2, patch_w, patch_h)

                # avoid degenerate boxes
                if w <= 0 or h <= 0:
                    continue

                f_out.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

        # save image patch (even if txt is empty)
        self.saveimagepatches(resizeimg, subimgname, left, up, patch_w, patch_h)

    def SplitSingle(self, name, rate, extent):
        img_path = os.path.join(self.imagepath, name + extent)
        img = cv2.imread(img_path)
        if img is None:
            return

        # original image size
        H0, W0 = img.shape[0], img.shape[1]

        # read YOLO label
        label_path = self.resolve_label_path(name)
        objects = self.parse_yolo_txt(label_path)

        # resize image if needed
        if rate != 1:
            resizeimg = cv2.resize(img, None, fx=rate, fy=rate, interpolation=cv2.INTER_CUBIC)
        else:
            resizeimg = img

        H, W = resizeimg.shape[0], resizeimg.shape[1]

        # convert all boxes to absolute xyxy in resized image coords
        objects_abs = []
        for obj in objects:
            x1, y1, x2, y2 = self.yolo_norm_to_abs_xyxy(obj, W0, H0)
            # scale to resized coords
            x1 *= rate; y1 *= rate; x2 *= rate; y2 *= rate
            objects_abs.append({'cls': obj['cls'], 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})

        outbasename = name + '__' + str(rate) + '__'

        left = 0
        while left < W:
            if left + self.subsize >= W:
                left = max(W - self.subsize, 0)
            up = 0
            while up < H:
                if up + self.subsize >= H:
                    up = max(H - self.subsize, 0)

                # actual patch size (important if image smaller than subsize)
                patch_w = min(self.subsize, W - left)
                patch_h = min(self.subsize, H - up)

                subimgname = outbasename + str(left) + '___' + str(up)
                self.savepatches(resizeimg, objects_abs, subimgname, left, up, patch_w, patch_h)

                if up + self.subsize >= H:
                    break
                up += self.slide

            if left + self.subsize >= W:
                break
            left += self.slide

    def splitdata(self, rate):
        imagelist = list_images(self.imagepath)
        imagenames = [custombasename(x) for x in imagelist if custombasename(x) != "Thumbs"]
        for name in imagenames:
            self.SplitSingle(name, rate, self.ext)


if __name__ == '__main__':
    split = splitbase_yolo(r'E:\BaiduNetdiskDownload\UAV-BASE-13', r'E:\BaiduNetdiskDownload\UAV-BASE-13\result', gap=100, subsize=1500, thresh=0.8, ext='.jpg')
    split.splitdata(1)