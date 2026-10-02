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

#this is the part for abides-ln-starter
python -m pip install -r requirements.txt
python -m abides_ln.smoke --backend toy --policy random --seed 7
python -m abides_ln.smoke --backend toy --policy market --seed 7
python -m abides_ln.smoke --backend toy --policy inactive --seed 7
python -m pytest -q