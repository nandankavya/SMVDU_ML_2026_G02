# Obtain the gas sensor data

Download [Alexander Vergara’s Gas Sensor Array Drift Dataset](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) (2012, [DOI](https://doi.org/10.24432/C5RP6W), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Use UCI 224, the edition without concentration labels.

From the repository root, assuming the downloaded archive is named `Dataset.zip` in Downloads, run

```sh
python -m zipfile -e "$HOME/Downloads/Dataset.zip" data
python src/preprocess.py
```

Adjust the ZIP name if needed. Check that the paths are `data/Dataset/batch1.dat` through `data/Dataset/batch10.dat`. Keep all data files local. The scripts standardize the original measurements and derive aggregate statistics and figures.
