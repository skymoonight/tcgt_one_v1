#!/bin/bash
# TCGT-One Environment Setup Script
# Ensures correct PyTorch and torch_geometric compatibility

set -e  # Exit on error

echo "🚀 Setting up TCGT-One environment..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
if [ "$(echo "$python_version >= 3.12" | bc -l)" -eq 0 ]; then
    echo "❌ Python 3.12+ required. Current: $python_version"
    exit 1
fi

echo "✅ Python version: $python_version"

# Create virtual environment if it doesn't exist
if [ ! -d "../venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv ../venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source ../venv/bin/activate

# Upgrade pip
echo "📈 Upgrading pip..."
pip install --upgrade pip

# Install PyTorch first (critical for compatibility)
echo "🔥 Installing PyTorch 2.4.1+cu121..."
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121

# Install PyTorch Geometric extensions with exact version matching
echo "📊 Installing PyTorch Geometric ecosystem..."
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv torch-geometric \
    -f https://data.pyg.org/whl/torch-2.4.0+cu121.html

# Install remaining dependencies
echo "📚 Installing remaining dependencies..."
pip install -r requirements-minimal.txt

# Verify installation
echo "🧪 Verifying installation..."
python3 -c "
import torch
import torch_geometric
import torch_scatter, torch_sparse, torch_cluster, torch_spline_conv
print(f'✅ PyTorch: {torch.__version__}')
print(f'✅ CUDA available: {torch.cuda.is_available()}')
print(f'✅ torch_geometric: {torch_geometric.__version__}')
print('✅ All packages imported successfully!')

# Test torch.compile compatibility
try:
    model = torch.nn.Linear(10, 1)
    compiled_model = torch.compile(model)
    print('✅ torch.compile working!')
except Exception as e:
    print(f'⚠️  torch.compile test failed: {e}')
"

echo "🎉 Environment setup complete!"
echo ""
echo "To activate the environment in the future:"
echo "source ../venv/bin/activate"
echo ""
echo "To start training:"
echo "python run_train.py --config configs/cadets.yaml"