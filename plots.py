import scrape.merra_scraping as download
from enum import Enum
from meteo_fetch import fetch
import matplotlib.pyplot as plt
import xarray as xr
import numpy as np
from scipy.signal.windows import flattop
from scipy.signal import periodogram
import os
import subprocess
import re

class month(Enum):
    JAN = 1
    FEB = 2
    MAR = 3
    APR = 4
    MAY = 5
    JUN = 6
    JUL = 7
    AUG = 8
    SPT = 9
    OCT = 10
    NOV = 11
    DEC = 12

git_root = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], text=True).strip()
def __get_dir_list(loc, field_id):
    files_dict = {}
    date_pattern = re.compile(r'\.(\d{8})\.nc4$')  # to extract date like .20240801.nc4

    for field in field_id:
        folder = os.path.join(git_root, 'temp', field, loc)
        files_dict[field] = {}

        if not os.path.isdir(folder):
            print(f"Warning: folder not found: {folder}")
            continue

        for filename in os.listdir(folder):
            match = date_pattern.search(filename)
            if not match:
                continue
            date = match.group(1)
            full_path = os.path.join(folder, filename)
            files_dict[field][date] = full_path

    return files_dict

def compute_fft(ax, var, color, title, fs=24, n_segments=1):
 
    var = np.asarray(var)
    segment_len = len(var) // n_segments
    trimmed_len = segment_len * n_segments
    signal = var[:trimmed_len]
    segments = signal.reshape((n_segments, segment_len))

    window = flattop(segment_len)
    power_list = []
    

    for seg in segments:
        seg = seg - np.nanmean(seg)
        seg_windowed = seg * window
        fft_vals = np.fft.fft(seg_windowed) / segment_len
        freqs = np.fft.fftfreq(segment_len, d=1/fs)

        num_harmonics = 10
        for n in range(1, num_harmonics + 1):
            harmonic_freq = n / days  # Hz
            target_idx = np.argmin(np.abs(freqs - harmonic_freq))

            # Zero out ±1 bins for each harmonic
            N = len(fft_vals)
            for i in range(-1, 2):
                idx = target_idx + i
                if 0 <= idx < N:
                    fft_vals[idx] = 0
                    sym_idx = (N - idx) % N
                    fft_vals[sym_idx] = 0

            print(f'Filtered harmonic: {freqs[target_idx]}')

        pos_freqs = freqs > 0
        power = np.abs(fft_vals[pos_freqs])**2
        power_list.append(power)

    power_array = np.stack(power_list)
    mean_power = np.mean(power_array, axis=0)
    std_power = np.std(power_array, axis=0)
    freqs = freqs[pos_freqs]

    top3_idx = np.argsort(power)[-3:]
    top3_idx = top3_idx[np.argsort(power[top3_idx])[::-1]]

    for i, idx in enumerate(top3_idx, start=1):
        freq = freqs[idx]
        cyc_per_year = freq * days
        pow_val = (mean_power[idx]/mean_power[top3_idx[0]]) * 100
        diurn_pow = (mean_power[365]/mean_power[top3_idx[0]]) * 100
        print(f"{title} {idx} Peak: {freq:.5f} Hz ({cyc_per_year:.2f} cycles/year), Power: {pow_val:.6f}")
    
    print(f'Relative Pow. for freq {freqs[365]:.2f}: {diurn_pow}')

    ax.set_title(title, loc='left', fontsize=14)
    ax.plot(freqs, mean_power, color=color)
    ax.fill_between(freqs, mean_power - std_power, mean_power + std_power, color=color, alpha=0.3)
    ax.set_xlim(0, 5)
    ax.set_xlabel('Frequency (cycles/day)')

def get_fields():
    field_id = []
    for _, _, field in dataset:
        for f in field:
            field_id.append(f)
    return field_id

def extract_variable(file):
    ds = xr.open_dataset(file, engine="netcdf4")
    variable = list(ds.keys())[0]
    values = ds[variable].values[:, 0, 0]
    ds.close()
    return values

username = 'YOUR_USERNAME'
password = 'YOUR_PASSWORD'
years = [2024]
months = [m for m in month]
days = 366

dataset = [
    [
        'M2I1NXASM',
        'inst1_2d_asm_Nx',
        [
            'T2M',
            'TQV',
            'TQL'
        ],
    ],
        [
        'M2T1NXRAD',
        'tavg1_2d_rad_Nx',
        [
            'CLDTOT'
        ]
    ]
]

VLA = [
    ('VLA', 34.0787492, -107.6177275),
]

WMO_dict = fetch(VLA[0], years, months[0])

# download.dowload_data(
#     username, 
#     password, 
#     years,
#     months, 
#     dataset,
#     VLA
# )


dates = []
fig, axs = plt.subplots(5, 1, figsize=(8, 10))
t2m, tpwv, tql, cldtot, wmo = [], [], [], [], []

field_id = get_fields()
files = __get_dir_list(loc='VLA', field_id=field_id)

for field, dates in files.items():
    dates = sorted(dates.items())
    file_num = 1
    for date, file in dates:
        match field:
            case 'T2M':
                t2m.append(extract_variable(file))
            case 'TQV':
                tpwv.append(extract_variable(file))
            case 'TQL':
                tql.append(extract_variable(file))
            case 'CLDTOT':
                cldtot.append(extract_variable(file))
                values = WMO_dict[f'{date}']

                # WMO
                for i in range(0, 24):
                    wmo.append(values[i])
            
        if file_num == days:
            break
        else:
            file_num += 1

sample_field = next(iter(files)); dates_in_field = sorted(files[sample_field].keys())
d_name = [dates_in_field[0], dates_in_field[days-1]]

# T2M
t2m = np.concatenate(t2m)
axs[0].plot(t2m, color='orange')
axs[0].set_title("T2M", loc='left')

# TPWV
tpwv = np.concatenate(tpwv)
axs[1].plot(tpwv, color='blue')
axs[1].set_title("TPWV", loc='left')

# TQL
tql = np.concatenate(tql)
axs[2].plot(tql, color='cyan')
axs[2].set_title("TQL", loc='left')

# CLDTOT
cldtot = np.concatenate(cldtot)
axs[3].plot(cldtot, color='purple')
axs[3].set_title("CLDTOT", loc='left')

# WMO
axs[4].plot(wmo, color='green')
axs[4].set_title("WMO", loc='left')

title = f'{d_name[0]}-{d_name[1]}'
fig.tight_layout() 
plt.suptitle(title, fontsize=16)
plt.savefig(f'{title}.png', dpi=300)

# FFT
plt.clf()
fig, axs = plt.subplots(4, 1, figsize=(12, 10), constrained_layout=True)

compute_fft(axs[0], t2m, 'orange', 'T2M FFT')
compute_fft(axs[1], tpwv, 'blue', 'TPWV FFT')
compute_fft(axs[2], tql, 'cyan', 'TPLW FFT')
compute_fft(axs[3], cldtot, 'purple', 'CLDTOT FFT')

title = f'FFT ({d_name[0]}-{d_name[1]})'
plt.suptitle(title, fontsize=18)
plt.savefig(f'{title}.png', dpi=300)