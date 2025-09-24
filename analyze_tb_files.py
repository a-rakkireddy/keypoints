#!/usr/bin/env python3
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import os
from datetime import datetime

def analyze_tb_file(file_path):
    """Analyze a single TensorBoard file"""
    print(f"\n📁 File: {os.path.basename(file_path)}")
    print(f"📊 Size: {os.path.getsize(file_path) / (1024*1024):.1f} MB")
    
    try:
        event_acc = EventAccumulator(file_path)
        event_acc.Reload()
        
        scalars = event_acc.Tags()['scalars']
        if 'train_loss' in scalars:
            train_loss = event_acc.Scalars('train_loss')
            if train_loss:
                print(f"🏷️ Train Loss Events: {len(train_loss)}")
                print(f"   Steps: {train_loss[0].step} → {train_loss[-1].step}")
                print(f"   Loss: {train_loss[0].value:.4f} → {train_loss[-1].value:.4f}")
        
        images = event_acc.Tags()['images']
        if images:
            print(f"🖼️ Image types: {len(images)} ({', '.join(images)})")
            
    except Exception as e:
        print(f"❌ Error reading file: {e}")

# Analyze all event files
files = [
    "data/models/keypoints/F/run_3/events.out.tfevents.1756188180.AvinashReddy.618.0",  # 26MB
    "data/models/keypoints/F/run_3/events.out.tfevents.1756137368.AvinashReddy.1100.0", # 5.8MB
    "data/models/keypoints/F/run_3/events.out.tfevents.1756372587.AvinashReddy.4501.0", # 2.5MB
]

print("🔍 ANALYZING TENSORBOARD FILES")
print("=" * 50)

for file_path in files:
    if os.path.exists(file_path):
        analyze_tb_file(file_path)
    else:
        print(f"❌ File not found: {file_path}")
