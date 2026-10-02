python -m pip install "setuptools<66" "wheel<0.38" "numpy==1.22.0" "Cython<3"
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install -r requirements-dev.txt
cd abides-core
python setup.py develop
cd ../abides-markets
python setup.py develop
cd ..