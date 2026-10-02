# gym==0.18.0 uses setup metadata rejected by newer setuptools releases.
python3 -m pip install "setuptools<66" "wheel<0.38"
python3 -m pip install "numpy==1.22.0" "Cython<3"
python3 -m pip install --no-build-isolation -r requirements.txt
python3 -m pip install -r requirements-dev.txt
cd abides-core
python3 setup.py install
cd ../abides-markets
python3 setup.py install
cd ../abides-gym
python3 setup.py install
cd ..
