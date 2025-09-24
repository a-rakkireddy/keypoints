#!/bin/bash
echo "🔄 Creating complete keypoints export..."

# Set export directory
EXPORT_DIR="keypoints"
mkdir -p $EXPORT_DIR

# 1. Export the entire codebase with checkpoints
echo "📁 Exporting code and checkpoints..."
tar --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='build/lib' \
    --exclude='keypoints.egg-info' \
    -czf $EXPORT_DIR/keypoints_complete.tar.gz .

# 2. Export conda environment
echo "🐍 Exporting conda environment..."
conda env export > $EXPORT_DIR/keypoints_environment.yml

# 3. Export pip packages with exact versions
echo "📦 Exporting pip requirements..."
pip freeze > $EXPORT_DIR/requirements_exact.txt

# 4. Export system information
echo "💻 Exporting system info..."
python --version > $EXPORT_DIR/python_version.txt
nvidia-smi > $EXPORT_DIR/gpu_info.txt
cat /etc/os-release > $EXPORT_DIR/os_info.txt 2>/dev/null || echo "OS info not available" > $EXPORT_DIR/os_info.txt

# 5. Export conda info
conda info > $EXPORT_DIR/conda_info.txt

# 6. Create manifest of what's included
echo "📋 Creating manifest..."
echo "=== KEYPOINTS COMPLETE EXPORT ===" > $EXPORT_DIR/MANIFEST.txt
echo "Export Date: $(date)" >> $EXPORT_DIR/MANIFEST.txt
echo "Export Size: $(du -sh keypoints_complete.tar.gz | cut -f1)" >> $EXPORT_DIR/MANIFEST.txt
echo "" >> $EXPORT_DIR/MANIFEST.txt
echo "=== INCLUDED CHECKPOINTS ===" >> $EXPORT_DIR/MANIFEST.txt
find data/models -name "*.mdl" -exec ls -lh {} \; >> $EXPORT_DIR/MANIFEST.txt 2>/dev/null || echo "No checkpoints found" >> $EXPORT_DIR/MANIFEST.txt
echo "" >> $EXPORT_DIR/MANIFEST.txt
echo "=== TENSORBOARD LOGS ===" >> $EXPORT_DIR/MANIFEST.txt
find data/models -name "events.out.tfevents.*" -exec ls -lh {} \; >> $EXPORT_DIR/MANIFEST.txt 2>/dev/null || echo "No logs found" >> $EXPORT_DIR/MANIFEST.txt

echo "✅ Export complete! Files in: $EXPORT_DIR/"
ls -la $EXPORT_DIR/