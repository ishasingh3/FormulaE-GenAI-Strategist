import os
import subprocess
import sys

def run_streamlit_app():
    """
    Runs the Streamlit dashboard application.
    """
    print("Starting Streamlit dashboard...")
    # Ensure the dashboard directory is in the path or specify the full path
    dashboard_app_path = os.path.join("dashboard", "app.py")
    if not os.path.exists(dashboard_app_path):
        print(f"Error: Streamlit app not found at {dashboard_app_path}. Please ensure dashboard/app.py exists.")
        return

    try:
        # Use subprocess to run streamlit command
        # The --server.port and --server.headless are useful for deployment environments
        subprocess.run([sys.executable, "-m", "streamlit", "run", dashboard_app_path], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running Streamlit app: {e}")
    except FileNotFoundError:
        print("Error: 'streamlit' command not found. Please ensure Streamlit is installed (`pip install streamlit`).")

if __name__ == "__main__":
    # First, ensure dummy data and retriever index are generated/populated
    print("Ensuring dummy telemetry data is generated...")
    try:
        from data.generate_dummy_telemetry import generate_dummy_telemetry
        # Changed num_laps from 50 to 100 for faster simulation as requested
        # If you want exactly 100 rows, change to: generate_dummy_telemetry(num_laps=1, points_per_lap=100)
        generate_dummy_telemetry(num_laps=1, points_per_lap=100) # Generates 100 laps * 100 points = 10,000 rows
        print("Dummy telemetry data generated.")
    except Exception as e:
        print(f"Could not generate dummy telemetry: {e}. Please check data/generate_dummy_telemetry.py.")

    # The retriever agent will populate its index when initialized by the Streamlit app,
    # so no explicit call needed here.

    run_streamlit_app()
