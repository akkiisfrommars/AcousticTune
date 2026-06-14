import numpy as np
import sounddevice as sd
import scipy.signal as signal
import time

# --- Configuration ---
SAMPLE_RATE = 44100  # Audio sample rate in Hz
BUFFER_SIZE = 1024   # Size of audio buffer for processing
TARGET_FREQUENCY = 1000 # Target frequency for analysis (Hz)

# --- Global Variables ---
compensation_filter = None

def analyze_audio(audio_data):
    """Analyzes audio data to detect resonance peaks."""
    # Simple frequency analysis using FFT
    yf = np.fft.fft(audio_data)
    xf = np.fft.fftfreq(len(audio_data), 1.0/SAMPLE_RATE)
    
    # Find the peak frequency around the target
    # In a real system, this would be more sophisticated
    # For this example, we'll just look for a dominant frequency
    # and assume it's a resonance if it's strong enough.
    
    # Find the index of the maximum magnitude in the positive frequency spectrum
    positive_freq_indices = np.where(xf >= 0)
    yf_positive = np.abs(yf[positive_freq_indices])
    xf_positive = xf[positive_freq_indices]
    
    if len(yf_positive) == 0:
        return None # No valid frequencies
        
    max_magnitude_index = np.argmax(yf_positive)
    peak_frequency = xf_positive[max_magnitude_index]
    peak_magnitude = yf_positive[max_magnitude_index]
    
    # Simple heuristic: if peak is strong and near target, consider it a resonance
    # In a real system, you'd compare this to a baseline and have thresholds.
    if peak_magnitude > 100 and abs(peak_frequency - TARGET_FREQUENCY) < 50:
        print(f"Detected resonance at {peak_frequency:.2f} Hz with magnitude {peak_magnitude:.2f}")
        return peak_frequency
    else:
        return None

def generate_compensation_filter(resonance_frequency):
    """Generates an inverse filter to counteract resonance."""
    # Create a notch filter to attenuate the resonance frequency
    # This is a very basic example. Real systems would use more advanced EQ.
    if resonance_frequency is None:
        return None
    
    # Design a Butterworth notch filter
    # The order and Q factor can be tuned
    order = 2
    # A higher Q factor means a narrower notch
    Q = 10.0 
    nyquist = 0.5 * SAMPLE_RATE
    normal_resonance = resonance_frequency / nyquist
    
    # Design the filter coefficients
    b, a = signal.iirnotch(normal_resonance, Q)
    
    print(f"Generated notch filter for {resonance_frequency} Hz.")
    return b, a

def apply_compensation(audio_data, filter_coeffs):
    """Applies the compensation filter to the audio data."""
    if filter_coeffs is None or audio_data is None:
        return audio_data
    
    b, a = filter_coeffs
    # Apply the filter using `filtfilt` for zero phase distortion
    # Note: `filtfilt` is computationally more expensive than `lfilter`
    # For real-time, `lfilter` might be preferred with careful state management.
    compensated_audio = signal.filtfilt(b, a, audio_data)
    return compensated_audio

def audio_callback(indata, outdata, frames, time, status):
    """Callback function for audio stream processing."""
    global compensation_filter

    if status:
        print(status)

    # Use input data for analysis
    audio_input = indata[:, 0] # Assuming mono input

    # Analyze ambient sound for resonances
    resonance = analyze_audio(audio_input)

    # If a resonance is detected, update the compensation filter
    if resonance is not None:
        compensation_filter = generate_compensation_filter(resonance)

    # Apply compensation to the output data
    # For simplicity, we'll just pass through the input if no compensation is active
    # In a real system, you'd mix input and processed output, or use a separate playback stream.
    if compensation_filter:
        # We need to process the output stream. For this example, we'll simulate
        # by applying the filter to the input and sending it to output.
        # A real system would have separate input and output streams and mix.
        processed_output = apply_compensation(audio_input, compensation_filter)
        outdata[:] = processed_output[:, np.newaxis] # Mono output
    else:
        # If no compensation, pass through the input (or silence, or pre-recorded audio)
        # Here, we'll just output silence if no compensation is active.
        outdata[:] = 0.0


def main():
    """Main function to set up and run the audio tuner."""
    print("Starting Dynamic Acoustic Resonance Tuner...")
    print(f"Sample Rate: {SAMPLE_RATE} Hz, Buffer Size: {BUFFER_SIZE}")
    print(f"Analyzing for resonance around {TARGET_FREQUENCY} Hz...")

    try:
        # Open audio stream
        # `duplex=True` enables both input and output
        with sd.Stream(callback=audio_callback, 
                         channels=1, 
                         samplerate=SAMPLE_RATE, 
                         blocksize=BUFFER_SIZE, 
                         duplex=True):
            print("Audio stream started. Press Ctrl+C to stop.")
            while True:
                time.sleep(1) # Keep the main thread alive

    except KeyboardInterrupt:
        print("\nStopping Dynamic Acoustic Resonance Tuner.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
