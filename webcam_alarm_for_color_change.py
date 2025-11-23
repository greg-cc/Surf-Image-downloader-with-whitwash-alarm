import os
import sys
import subprocess
import re
import winsound
import time
import datetime
import numpy as np
import plotille

# This command enables ANSI color codes in the Windows console
os.system('')
# Set the console's code page to UTF-8
os.system('chcp 65001')

# -----------------------------------------------------------------------------
# USER CONFIGURATION
# Adjust the settings below to match your environment.
# -----------------------------------------------------------------------------
DEBUG_MODE = True
IMAGE_DIRECTORY = "E:\\downloads\\surfimages\\pbcphotos"
CROP_REGION_GEOMETRY = "100x100+50+50"
MAX_HISTORY_SIZE = 128
MIN_SENSITIVITY_MULTIPLIER = 1.3
MAX_SENSITIVITY_MULTIPLIER = 4.0
MIN_THRESHOLD_PERCENT = 1.0
ATR_LOOKBACK_PERIOD = 5
# -----------------------------------------------------------------------------

# --- Global Color Codes ---
GREEN = '\033[92m'
WHITE = '\033[97m'
RESET = '\033[0m'

class SurfcamMonitor:
    def __init__(self, debug_mode, image_directory, min_multiplier, max_multiplier, min_threshold_percent, atr_lookback_period):
        self.debug_mode = debug_mode
        self.image_directory = image_directory
        self.min_anomaly_multiplier = min_multiplier
        self.max_anomaly_multiplier = max_multiplier
        self.min_threshold_percent = min_threshold_percent
        self.atr_lookback_period = atr_lookback_period
        self.jump_history = []
        self.max_history_size = MAX_HISTORY_SIZE
        self.crop_region_geometry = CROP_REGION_GEOMETRY
        self.predicted_difference = 0.0
        self.std_dev = 0.0
        self.atr = 0.0
        self.upper_trigger = 0.0
        self.lower_trigger = 0.0
        self.abs_difference_percent = 0.0
        self.detected_cycles = []
        self.min_volatility_observed = None
        self.max_volatility_observed = None
        self.dynamic_anomaly_multiplier = (min_multiplier + max_multiplier) / 2

    def _convert_magick_to_float(self, input_float_str, verbose=True):
        if self.debug_mode and verbose:
            print(f"DEBUG: _convert_magick_to_float received '{input_float_str}'")
        if not isinstance(input_float_str, str):
            print("ERROR: _convert_magick_to_float received non-string input.")
            return 0.0, 1
        sanitized_input = input_float_str.replace(',', '.')
        try:
            float_val = float(sanitized_input)
            if self.debug_mode and verbose:
                print(f"DEBUG: Converted to float: {float_val}")
            return float_val, 0
        except ValueError:
            print(f"ERROR: _convert_magick_to_float received unparsable input: '{input_float_str}'.")
            return 0.0, 1

    def _calculate_dynamic_threshold(self, image_path, percentile=99):
        print(f"Calculating dynamic threshold for: '{image_path}'")
        command_str = f'magick "{image_path}" -colorspace gray -format %c histogram:info:-'
        try:
            process = subprocess.run(command_str, capture_output=True, text=True, check=True, shell=True)
            histogram_output = process.stdout
        except subprocess.CalledProcessError as e:
            print(f"ERROR: ImageMagick command failed with exit code {e.returncode}.")
            print(f"Stderr: {e.stderr}")
            return 0, 1
        except FileNotFoundError:
            print("ERROR: ImageMagick 'magick.exe' not found. Please ensure it's in your PATH.")
            sys.exit(1)
        total_pixels = 0
        parsed_histogram = {}
        pixel_pattern = re.compile(r'^\s*(\d+):\s*\(.*?\)\s*#.*?gray\((\d+\.?\d*)%\)')
        for line in histogram_output.splitlines():
            match = pixel_pattern.search(line)
            if match:
                try:
                    pixel_count = int(match.group(1))
                    gray_percent = float(match.group(2))
                    gray_value = int(round(gray_percent))
                    parsed_histogram[gray_value] = parsed_histogram.get(gray_value, 0) + pixel_count
                    total_pixels += pixel_count
                except (ValueError, IndexError):
                    continue
        if total_pixels == 0:
            return 0, 1
        target_percentile_count = total_pixels * (percentile / 100)
        current_count = 0
        dynamic_threshold = 0
        for gray_percent_value in sorted(parsed_histogram.keys()):
            current_count += parsed_histogram[gray_percent_value]
            if current_count >= target_percentile_count:
                dynamic_threshold = gray_percent_value
                break
        print(f"  > Dynamic threshold calculated: {dynamic_threshold}%")
        return dynamic_threshold, 0

    def _calculate_near_white_percentage(self, image_path, verbose=True):
        if not os.path.exists(image_path):
            if verbose: print(f"ERROR: Image file not found: '{image_path}'.")
            return 0.0, 1
        if verbose: print(f"Calculating near-white percentage for: '{image_path}'")
        command_str = f'magick "{image_path}" -crop "{self.crop_region_geometry}" +repage -colorspace gray -format "%[fx:mean*100]" info:'
        try:
            process = subprocess.run(command_str, capture_output=True, text=True, check=True, shell=True)
            magick_output_raw = process.stdout.strip()
            if not magick_output_raw:
                if verbose: print(f"ERROR: ImageMagick failed to process '{image_path}'.")
                return 0.0, 1
            return self._convert_magick_to_float(magick_output_raw, verbose=verbose)
        except subprocess.CalledProcessError as e:
            if verbose:
                print(f"ERROR: ImageMagick command failed with exit code {e.returncode}.")
            return 0.0, 1
        except FileNotFoundError:
            if verbose: print("ERROR: ImageMagick 'magick.exe' not found. Please ensure it's in your PATH.")
            sys.exit(1)

    def _backload_history(self):
        print("--- Backloading historical data, this may take a moment... ---")
        all_files = sorted([f for f in os.listdir(self.image_directory) if f.lower().endswith('.jpg')])
        files_to_process = all_files[-(self.max_history_size + 1):]
        
        if len(files_to_process) < 2:
            print("Not enough historical files to backload.")
            return

        for i in range(len(files_to_process) - 1):
            source_basename = files_to_process[i]
            target_basename = files_to_process[i+1]
            source_path = os.path.join(self.image_directory, source_basename)
            target_path = os.path.join(self.image_directory, target_basename)

            source_percent, err1 = self._calculate_near_white_percentage(source_path, verbose=False)
            target_percent, err2 = self._calculate_near_white_percentage(target_path, verbose=False)

            if err1 != 0 or err2 != 0:
                continue

            diff = abs(source_percent - target_percent)
            timestamp = os.path.getmtime(target_path)
            self.jump_history.append((timestamp, diff, target_basename))
        
        self.jump_history.sort(key=lambda x: x[0])
        print(f"--- Backloaded {len(self.jump_history)} historical data points. ---")

    def _run_analysis(self):
        try:
            subprocess.run(['magick', '-version'], check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("ERROR: ImageMagick 'magick.exe' not found. Please ensure it is in your system's PATH.")
            sys.exit(1)
        print("\n--- Running Analysis Cycle ---")
        all_files = [os.path.join(self.image_directory, f) for f in os.listdir(self.image_directory) if f.lower().endswith('.jpg')]
        if len(all_files) < 2:
            print("ERROR: Less than two JPG files found.")
            return
        all_files.sort(key=os.path.getmtime)
        source_image_path, target_image_path = all_files[-2:]
        print("\nComparing:")
        print(f"      Source (Older): '{os.path.basename(source_image_path)}'")
        print(f"      Target (Newer): '{os.path.basename(target_image_path)}'")
        
        source_percent, err = self._calculate_near_white_percentage(source_image_path, verbose=True)
        if err != 0: return
        target_percent, err = self._calculate_near_white_percentage(target_image_path, verbose=True)
        if err != 0: return
        
        self.abs_difference_percent = abs(source_percent - target_percent)
        target_filename = os.path.basename(target_image_path)
        self.jump_history.append((time.time(), self.abs_difference_percent, target_filename))
        
        if len(self.jump_history) > self.max_history_size:
            self.jump_history.pop(0)

    def _analyze_cycles(self, differences, timestamps):
        n_samples = len(differences)
        if n_samples < 32:
            self.detected_cycles = []
            return

        sample_spacing = np.mean(np.diff(timestamps))
        if sample_spacing <= 0:
            self.detected_cycles = []
            return

        fft_values = np.fft.fft(differences)
        fft_freq = np.fft.fftfreq(n_samples, sample_spacing)

        positive_mask = fft_freq > 0
        frequencies = fft_freq[positive_mask]
        magnitudes = np.abs(fft_values[positive_mask])

        if len(magnitudes) == 0:
            self.detected_cycles = []
            return

        top_indices = np.argsort(magnitudes)[-2:]
        top_periods = [(1 / frequencies[i]) / 60 for i in top_indices]
        top_periods.reverse()
        self.detected_cycles = top_periods

    def _calculate_metrics(self):
        self.predicted_difference = 0.0
        self.std_dev = 0.0
        self.atr = 0.0
        self.upper_trigger = 0.0
        self.lower_trigger = 0.0
        fallback_warning = len(self.jump_history) <= 2
        
        if not fallback_warning:
            timestamps_list, differences_list, _ = zip(*self.jump_history)
            timestamps = np.array(timestamps_list)
            differences = np.array(differences_list)

            self._analyze_cycles(differences, timestamps)

            poly_degree = 2 if len(self.jump_history) > 3 else 1
            poly = np.polyfit(timestamps, differences, poly_degree)
            next_timestamp = timestamps[-1] + 60
            self.predicted_difference = np.polyval(poly, next_timestamp)
            residuals = differences - np.polyval(poly, timestamps)
            self.std_dev = np.std(residuals)
            true_ranges = [abs(diff - self.predicted_difference) for diff in differences]
            self.atr = np.mean(true_ranges[-self.atr_lookback_period:])
            
            volatility_measure = max(self.std_dev, self.atr)

            if self.min_volatility_observed is None or volatility_measure < self.min_volatility_observed:
                self.min_volatility_observed = volatility_measure
            if self.max_volatility_observed is None or volatility_measure > self.max_volatility_observed:
                self.max_volatility_observed = volatility_measure
            
            vol_range = self.max_volatility_observed - self.min_volatility_observed
            if vol_range > 0.0001:
                normalized_vol = (volatility_measure - self.min_volatility_observed) / vol_range
                mult_range = self.max_anomaly_multiplier - self.min_anomaly_multiplier
                self.dynamic_anomaly_multiplier = self.min_anomaly_multiplier + (normalized_vol * mult_range)
            else:
                self.dynamic_anomaly_multiplier = (self.min_anomaly_multiplier + self.max_anomaly_multiplier) / 2
            
            self.upper_trigger = self.predicted_difference + self.dynamic_anomaly_multiplier * volatility_measure
            self.lower_trigger = max(self.predicted_difference - self.dynamic_anomaly_multiplier * volatility_measure, 0)
        else:
            self.upper_trigger = self.min_threshold_percent
            self.detected_cycles = []

    def _display_chart(self):
        if len(self.jump_history) < 1:
            print("No history yet, waiting for first calculation...")
            return

        if len(self.jump_history) < 2:
            print("Surfcam Monitor Jump History\n")
            print("Waiting for more data to generate a chart...")
        else:
            timestamps_list, differences_list, _ = zip(*self.jump_history)
            timestamps = np.array(timestamps_list)
            differences = np.array(differences_list)
            
            start_time = timestamps[0]
            relative_minutes = (timestamps - start_time) / 60.0

            fig = plotille.Figure()
            fig.width = 80
            fig.height = 20
            fig.origin = False
            fig.x_label = f"Time (Minutes since {time.strftime('%H:%M:%S', time.localtime(start_time))})"
            fig.y_label = 'Difference (%)'

            fig.scatter(relative_minutes, differences, label='Current Value')
            
            fallback_warning = len(self.jump_history) <= 2
            if not fallback_warning:
                poly_degree = 2 if len(self.jump_history) > 3 else 1
                poly = np.polyfit(relative_minutes, differences, poly_degree)
                trend_x = np.linspace(relative_minutes[0], relative_minutes[-1], 100)
                trend_y = np.polyval(poly, trend_x)
                fig.plot(trend_x, trend_y, label='Predicted Trend')
                fig.plot([relative_minutes[0], relative_minutes[-1]], [self.upper_trigger, self.upper_trigger], label='Upper Trigger')
                fig.plot([relative_minutes[0], relative_minutes[-1]], [self.lower_trigger, self.lower_trigger], label='Lower Trigger')
            
            print("Surfcam Monitor Jump History\n")
            print(fig.show(legend=True))
        
        print("\n--- Recent Values " + "-" * 23)
        history_to_show = self.jump_history[-5:]
        history_to_show.reverse()
        for i, entry in enumerate(history_to_show):
            value = entry[1]
            filename = entry[2]
            label = "Current:" if i == 0 else f"Prev. {-i}:"
            print(f"  {label:<10} {value} % ({filename})")
        print("-" * 40)

        print("\n" + "--- Metrics " + "=" * 30)
        fallback_warning = len(self.jump_history) <= 2
        if not fallback_warning:
            print(f"  {'Dynamic Multiplier:':<25} {self.dynamic_anomaly_multiplier:.2f}")
            print(f"  {'Predicted Trend:':<25} {self.predicted_difference} %")
            print(f"  {'Std. Deviation:':<25} {self.std_dev} %")
            print(f"  {'Average True Range (ATR):':<25} {self.atr} %")
            
            if self.detected_cycles:
                print(f"  {'Dominant Cycle:':<25} {self.detected_cycles[0]:.1f} min")
                if len(self.detected_cycles) > 1:
                    print(f"  {'Secondary Cycle:':<25} {self.detected_cycles[1]:.1f} min")
        else:
            print("  (Waiting for more data to calculate metrics)")
        print("=" * 40)

    def run_cycle(self):
        self._run_analysis()
        self._calculate_metrics()
        self._display_chart()
        self._check_for_jump()

    def _check_for_jump(self):
        if not self.jump_history:
             return
             
        jump_detected = False
        fallback_warning = len(self.jump_history) <= 2
        current_diff = self.jump_history[-1][1]

        if not fallback_warning:
            if current_diff > self.upper_trigger or current_diff < self.lower_trigger:
                jump_detected = True
        else:
            if current_diff > self.min_threshold_percent:
                jump_detected = True
                
        if jump_detected:
            print("\n!!! SIGNIFICANT JUMP DETECTED !!!")
            try:
                winsound.PlaySound('C:\\Windows\\Media\\Ring05.wav', winsound.SND_FILENAME)
                timestamp_str = time.strftime("%Y%m%d-%H%M%S")
                filename = f"jump_detected_{timestamp_str}.txt"
                with open(filename, "w") as f:
                    f.write(f"Jump detected at: {time.ctime()}\n")
                    f.write(f"Absolute Difference: {current_diff}%\n")
                    f.write(f"Upper Trigger: {self.upper_trigger}%\n")
                    f.write(f"Lower Trigger: {self.lower_trigger}%\n")
                print(f"Alarm triggered and log file '{filename}' created.")
            except Exception as e:
                print(f"Warning: Could not play sound file. Error: {e}")
        else:
            print("\nNo significant jump detected.")


if __name__ == "__main__":
    monitor = SurfcamMonitor(debug_mode=DEBUG_MODE,
                             image_directory=IMAGE_DIRECTORY,
                             min_multiplier=MIN_SENSITIVITY_MULTIPLIER,
                             max_multiplier=MAX_SENSITIVITY_MULTIPLIER,
                             min_threshold_percent=MIN_THRESHOLD_PERCENT,
                             atr_lookback_period=ATR_LOOKBACK_PERIOD)
    
    monitor._backload_history()

    while True:
        monitor.run_cycle()
        print("\nWaiting 60 seconds before next run...")
        time.sleep(60)
