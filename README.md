# Walking and Running Analysis
A Streamlit app that analyzes accelerometer and GPS data from a walking and running experiment. It estimates steps, distance, speed, and step length, and displays plots and the GPS route.

### Features
- Smooths acceleration data with a low-pass filter.
- Estimates steps using zero crossings, extrema, peak detection, and Fourier analysis.
- Separates the recording into slow walking, fast walking, and running.
- Calculates GPS distance, average speed, and average step length.
- Displays acceleration plots, Fourier results, and a GPS route map.

### Data
The app loads these CSV files from the repository’s main branch:

- `data/experiment2/LinearAcceleration2.csv`
- `data/experiment2/Location2.csv`

The acceleration CSV needs `Time (s)` and `Linear Acceleration z (m/s^2)` columns. The location CSV needs `Time (s)` and columns whose names start with `Latitude` and `Longitude`.

The app fetches the data from GitHub, so an internet connection is required. The location data contains GPS coordinates and is publicly accessible in this repository.

### Run from GitHub
Install the required packages, then run the app directly from its GitHub URL:
```
python -m pip install streamlit pandas numpy matplotlib scipy
python -m streamlit run "https://raw.githubusercontent.com/veeeraks/ma-fy-projekti/main/app.py"
```
On Windows, if python uses the wrong Python version, replace it with the Python launcher and your version, for example `py -3.12 -m streamlit run app.py`.
