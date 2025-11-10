#!/usr/bin/env python3
"""
CLAHE CLI utility
Usage examples:
  python clahe_cli.py --mode single --input img.jpg --output out.jpg --color lab --clipLimit 3.0 --tileGridSize 8,8 --show
  python clahe_cli.py --mode batch --input_dir ./in --output_dir ./out --color lab
  python clahe_cli.py --mode webcam --video_source 0 --color lab
  python clahe_cli.py --mode video --input vid.mp4 --output out_vid.mp4 --color lab
"""
import cv2
import numpy as np
import os
import argparse
import sys
from typing import Tuple

def parse_tile_grid(s: str) -> Tuple[int,int]:
    parts = [p.strip() for p in s.split(',')]
    if len(parts) == 1:
        return (int(parts[0]), int(parts[0]))
    elif len(parts) == 2:
        return (int(parts[0]), int(parts[1]))
    else:
        raise argparse.ArgumentTypeError("tileGridSize must be like '8,8' or '8'")

def apply_clahe_gray(img_gray, clipLimit=2.0, tileGridSize=(8,8)):
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    return clahe.apply(img_gray)

def apply_clahe_lab(img_bgr, clipLimit=2.0, tileGridSize=(8,8)):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def apply_clahe_hsv(img_bgr, clipLimit=2.0, tileGridSize=(8,8)):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    v2 = clahe.apply(v)
    hsv2 = cv2.merge((h, s, v2))
    return cv2.cvtColor(hsv2, cv2.COLOR_HSV2BGR)

def process_image_file(input_path, output_path, color_mode='lab', clipLimit=2.0, tileGridSize=(8,8), show=False):
    img = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {input_path}")
    if color_mode == 'lab':
        out = apply_clahe_lab(img, clipLimit=clipLimit, tileGridSize=tileGridSize)
    elif color_mode == 'hsv':
        out = apply_clahe_hsv(img, clipLimit=clipLimit, tileGridSize=tileGridSize)
    elif color_mode == 'gray':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out_gray = apply_clahe_gray(gray, clipLimit=clipLimit, tileGridSize=tileGridSize)
        # convert to BGR for saving/display consistency
        out = cv2.cvtColor(out_gray, cv2.COLOR_GRAY2BGR)
    else:
        raise ValueError("color_mode must be one of: lab, hsv, gray")

    # save
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    cv2.imwrite(output_path, out)
    if show:
        # show using OpenCV window (press any key to close)
        before = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        after = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12,6))
        plt.subplot(1,2,1); plt.title("Before"); plt.axis('off'); plt.imshow(before)
        plt.subplot(1,2,2); plt.title("After (CLAHE)"); plt.axis('off'); plt.imshow(after)
        plt.show()
    return output_path

def process_batch(input_dir, output_dir, color_mode='lab', clipLimit=2.0, tileGridSize=(8,8), show=False):
    if not os.path.isdir(input_dir):
        raise ValueError("input_dir does not exist or is not a directory")
    os.makedirs(output_dir, exist_ok=True)
    supported = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(supported)]
    if not files:
        print("No supported images found in:", input_dir)
        return
    for fname in files:
        in_path = os.path.join(input_dir, fname)
        out_path = os.path.join(output_dir, fname)
        try:
            process_image_file(in_path, out_path, color_mode=color_mode, clipLimit=clipLimit, tileGridSize=tileGridSize, show=show)
            print("Processed:", in_path, "->", out_path)
        except Exception as e:
            print("Failed:", in_path, ":", e)

def process_video_stream(cap, out_path=None, color_mode='lab', clipLimit=2.0, tileGridSize=(8,8), show=True):
    writer = None
    if out_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w,h))
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if color_mode == 'lab':
            out = apply_clahe_lab(frame, clipLimit=clipLimit, tileGridSize=tileGridSize)
        elif color_mode == 'hsv':
            out = apply_clahe_hsv(frame, clipLimit=clipLimit, tileGridSize=tileGridSize)
        elif color_mode == 'gray':
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            out_gray = apply_clahe_gray(gray, clipLimit=clipLimit, tileGridSize=tileGridSize)
            out = cv2.cvtColor(out_gray, cv2.COLOR_GRAY2BGR)
        else:
            out = frame
        if writer:
            writer.write(out)
        if show:
            combined = np.hstack((cv2.resize(frame, (0,0), fx=0.6, fy=0.6), cv2.resize(out, (0,0), fx=0.6, fy=0.6)))
            cv2.imshow('Original (left) | CLAHE (right) - press q to quit', combined)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    if out_path:
        print("Saved processed video to:", out_path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['single','batch','video','webcam'], required=True, help='single | batch | video | webcam')
    ap.add_argument('--input', help='input file for single/video mode')
    ap.add_argument('--input_dir', help='input directory for batch mode')
    ap.add_argument('--output', help='output file (single or video) or output_dir for batch')
    ap.add_argument('--output_dir', help='output directory for batch mode')
    ap.add_argument('--color', choices=['lab','hsv','gray'], default='lab', help='how to apply CLAHE for color images')
    ap.add_argument('--clipLimit', type=float, default=2.0)
    ap.add_argument('--tileGridSize', type=parse_tile_grid, default=(8,8))
    ap.add_argument('--video_source', default='0', help='webcam index (0) or video file for video mode if not using --input')
    ap.add_argument('--show', action='store_true', help='show results (matplotlib for single, live windows for video/webcam)')
    args = ap.parse_args()

    if args.mode == 'single':
        if not args.input:
            ap.error('--input required for single mode')
        out = args.output or os.path.splitext(args.input)[0] + '_clahe.jpg'
        process_image_file(args.input, out, color_mode=args.color, clipLimit=args.clipLimit, tileGridSize=args.tileGridSize, show=args.show)
        print("Wrote:", out)
    elif args.mode == 'batch':
        inp = args.input_dir or args.input
        outdir = args.output_dir or args.output or './clahe_out'
        if not inp:
            ap.error('--input_dir (or --input) required for batch mode')
        process_batch(inp, outdir, color_mode=args.color, clipLimit=args.clipLimit, tileGridSize=args.tileGridSize, show=args.show)
    elif args.mode == 'video':
        video_path = args.input or args.video_source
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            ap.error(f"Could not open video: {video_path}")
        out_path = args.output or os.path.splitext(video_path)[0] + '_clahe.mp4'
        process_video_stream(cap, out_path=out_path, color_mode=args.color, clipLimit=args.clipLimit, tileGridSize=args.tileGridSize, show=args.show)
    elif args.mode == 'webcam':
        try:
            src = int(args.video_source)
        except:
            src = args.video_source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            ap.error(f"Could not open webcam: {args.video_source}")
        out_path = args.output  # optional
        process_video_stream(cap, out_path=out_path, color_mode=args.color, clipLimit=args.clipLimit, tileGridSize=args.tileGridSize, show=True)
    else:
        ap.error("Unknown mode")

if __name__ == '__main__':
    main()