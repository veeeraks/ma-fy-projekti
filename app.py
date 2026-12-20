import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import butter, filtfilt, find_peaks

st.set_page_config(page_title="Walking and Running Analysis", layout="wide")
st.title("Walking and Running Analysis")

acceleration_url = (
    "https://raw.githubusercontent.com/veeeraks/ma-fy-projekti/main/"
    "data/experiment2/LinearAcceleration2.csv"
)
location_url = (
    "https://raw.githubusercontent.com/veeeraks/ma-fy-projekti/main/"
    "data/experiment2/Location2.csv"
)

acceleration_df = pd.read_csv(acceleration_url)
location_df = pd.read_csv(location_url)

time_column = "Time (s)"
acceleration_column = "Linear Acceleration z (m/s^2)"

# Finding the latitude and longitude columns in the location CSV.
latitude_column = next(
    (column for column in location_df.columns if column.startswith("Latitude")),
    None,
)
longitude_column = next(
    (column for column in location_df.columns if column.startswith("Longitude")),
    None,
)
if time_column not in location_df or latitude_column is None or longitude_column is None:
    st.error("The location CSV is missing a required time, latitude, or longitude column.")
    st.stop()


# Sorting the acceleration samples and preparing the time and acceleration arrays.
acceleration_df = acceleration_df.sort_values(time_column)

time = acceleration_df[time_column].to_numpy(dtype=float)
raw_acceleration = acceleration_df[acceleration_column].to_numpy(dtype=float)
time_differences = np.diff(time)
positive_time_differences = time_differences[time_differences > 0]
if positive_time_differences.size == 0:
    st.error("The acceleration data must contain increasing timestamps.")
    st.stop()


# Estimating the sample rate and validating the low-pass filter settings.
sample_rate = 1 / np.median(positive_time_differences)
filter_order = 3
cutoff_hz = 4.0
if cutoff_hz >= sample_rate / 2:
    st.error("The acceleration sample rate is too low for the 4 Hz filter.")
    st.stop()

b, a = butter(filter_order, cutoff_hz / (sample_rate / 2), btype="low")


# Apply the low-pass filter to smooth the acceleration signal.
filtered_acceleration = filtfilt(b, a, raw_acceleration)


# Divide the recording into slow-walking, fast-walking, and running periods.
slow_end_s = 135
run_start_s = 253
segment_masks = {
    "Slow walking": time < slow_end_s,
    "Fast walking": (time >= slow_end_s) & (time < run_start_s),
    "Running": time >= run_start_s,
}

# Estimate steps using acceleration extrema, zero crossings, and peaks.
acceleration_differences = np.diff(filtered_acceleration)
extrema_count = np.count_nonzero(
    acceleration_differences[:-1] * acceleration_differences[1:] < 0
)
zero_crossing_count = np.count_nonzero(
    filtered_acceleration[:-1] * filtered_acceleration[1:] < 0
)
peak_step_count = int(extrema_count / 2)
zero_crossing_step_count = int(zero_crossing_count / 2)

peaks, _ = find_peaks(
    filtered_acceleration,
    distance=max(1, int(sample_rate / 4)),
)


# Use the dominant Fourier frequency in each activity period to estimate steps.
fourier_step_counts = {}
total_fourier_steps = 0
power_spectra = []

for name, mask in segment_masks.items():
    segment_time = time[mask]
    segment_acceleration = filtered_acceleration[mask]
    sample_count = len(segment_acceleration)
    if sample_count < 3:
        st.error(f"Not enough acceleration samples in the {name.lower()} segment.")
        st.stop()

    duration_s = segment_time[-1] - segment_time[0]
    if duration_s <= 0:
        st.error(f"The {name.lower()} segment must have a positive duration.")
        st.stop()

    dt = duration_s / (sample_count - 1)
    segment_sample_rate = 1 / dt
    centered_acceleration = segment_acceleration - np.mean(segment_acceleration)

    fourier = np.fft.fft(centered_acceleration, sample_count)
    frequency = np.fft.fftfreq(sample_count, dt)
    psd = np.abs(fourier) ** 2 / (segment_sample_rate * sample_count)

    valid_bins = np.flatnonzero(
        (frequency >= 0.5) & (frequency <= 4.0)
    )
    if valid_bins.size == 0:
        st.error(f"No Fourier frequency bins are available for the {name.lower()} segment.")
        st.stop()

    dominant_bin = valid_bins[np.argmax(psd[valid_bins])]
    dominant_frequency = frequency[dominant_bin]
    steps = round(duration_s * dominant_frequency)
    fourier_step_counts[name] = steps
    total_fourier_steps += steps

    positive_bins = frequency >= 0
    power_spectra.append(
        (name, frequency[positive_bins], psd[positive_bins], dominant_frequency, steps)
    )

average_steps = round((len(peaks) + total_fourier_steps) / 2)


# Sort GPS samples, then calculate route distance and average speed.
location_df = location_df.sort_values(time_column)
if len(location_df) < 2:
    st.error("The location data must contain at least two GPS points.")
    st.stop()

latitude = np.radians(location_df[latitude_column].to_numpy(dtype=float))
longitude = np.radians(location_df[longitude_column].to_numpy(dtype=float))
dlat = np.diff(latitude)
dlon = np.diff(longitude)
haversine_a = (
    np.sin(dlat / 2) ** 2
    + np.cos(latitude[:-1]) * np.cos(latitude[1:]) * np.sin(dlon / 2) ** 2
)
segment_distances = 2 * 6_371_000 * np.arcsin(
    np.sqrt(np.clip(haversine_a, 0, 1))
)
total_distance_m = segment_distances.sum()
elapsed_time_s = (
    location_df[time_column].iloc[-1] - location_df[time_column].iloc[0]
)
if elapsed_time_s <= 0:
    st.error("The GPS data must span a positive amount of time.")
    st.stop()

average_speed_km_h = (total_distance_m / elapsed_time_s) * 3.6
average_step_length_m = total_distance_m / average_steps if average_steps else 0
minutes, seconds = divmod(round(elapsed_time_s), 60)


# Display s and plots
st.divider()
st.subheader("Overall metrics")
metric_columns = st.columns(5)
metric_columns[0].metric("Average speed", f"{average_speed_km_h:.2f} km/h")
metric_columns[1].metric("Duration", f"{minutes} min {seconds} sec")
metric_columns[2].metric("Distance", f"{total_distance_m:.1f} m")
metric_columns[3].metric("Average step length", f"{average_step_length_m:.2f} m")
metric_columns[4].metric(
    "Average steps (peak count/Fourier)",
    average_steps,
)

st.divider()
st.subheader("Filtered acceleration and detected steps")
step_count_rows = [
    {"Method": "Zero crossings", "Step estimate": str(zero_crossing_step_count)},
    {"Method": "Extrema", "Step estimate": str(peak_step_count)},
    {"Method": "Peak detection", "Step estimate": str(len(peaks))},
]
st.dataframe(pd.DataFrame(step_count_rows), hide_index=True, width="stretch")
average_acceleration_steps = round(
    np.mean([zero_crossing_step_count, peak_step_count, len(peaks)])
)
st.write(
    f"Average of acceleration-based step estimates: "
    f"**{average_acceleration_steps}**"
)

figure, axis = plt.subplots(figsize=(12, 4))
axis.plot(time, raw_acceleration, label="Original z-acceleration", alpha=0.5, linewidth=0.8)
axis.plot(time, filtered_acceleration, label="Filtered z-acceleration", linewidth=0.8)
axis.set_xlabel("Time (s)")
axis.set_ylabel("Acceleration (m/s²)")
axis.set_title("Filtered z-acceleration")
axis.grid(True)
axis.legend()
st.pyplot(figure)
plt.close(figure)


figure, axis = plt.subplots(figsize=(12, 4))
for name, mask in segment_masks.items():
    axis.plot(time[mask], filtered_acceleration[mask], label=name, linewidth=0.8)
axis.axvline(slow_end_s, color="black", linestyle="--")
axis.axvline(run_start_s, color="black", linestyle="--")
axis.set_xlabel("Time (s)")
axis.set_ylabel("Filtered acceleration (m/s²)")
axis.set_title("Filtered acceleration by activity")
axis.grid(True)
axis.legend()
st.pyplot(figure)
plt.close(figure)


st.divider()
st.subheader("Fourier power spectrum")
fourier_rows = [
    {
        "Activity": name,
        "Dominant frequency (Hz)": f"{dominant_frequency:.1f}",
        "Fourier step estimate": str(steps),
    }
    for name, _, _, dominant_frequency, steps in power_spectra
]
st.dataframe(pd.DataFrame(fourier_rows), hide_index=True, width="stretch")
st.write(f"Total Fourier step estimate: **{total_fourier_steps}**")

figure, axis = plt.subplots(figsize=(12, 5))
for name, frequency, psd, dominant_frequency, steps in power_spectra:
    axis.plot(frequency, psd, label=name, linewidth=0.8)
axis.set_xlim(0, 12)
axis.set_xlabel("Frequency (Hz)")
axis.set_ylabel("Power spectral density")
axis.set_title("Filtered z-acceleration power spectrum")
axis.grid(True)
axis.legend()
st.pyplot(figure)
plt.close(figure)


st.divider()
st.subheader("GPS route")
route = location_df.rename(
    columns={latitude_column: "latitude", longitude_column: "longitude"}
)
route["size"] = 1
st.map(
    route[["latitude", "longitude", "size"]],
    latitude="latitude",
    longitude="longitude",
    size="size",
)
