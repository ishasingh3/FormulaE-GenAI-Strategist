import os
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI # Changed: Import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load environment variables from .env file
load_dotenv()

class DataInterpreterAgent:
    """
    The Data Interpreter Agent uses an LLM to summarize telemetry patterns
    and identify anomalies from the latest racing data.
    """
    def __init__(self, model_name="gpt-4o"): # Changed: Default model to gpt-4o for OpenAI
        """
        Initializes the DataInterpreterAgent with an LLM.

        Args:
            model_name (str): The name of the OpenAI model to use.
        """
        try:
            api_key = os.getenv("OPENAI_API_KEY") # Changed: Look for OPENAI_API_KEY
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment variables. Please set it in your .env file.")
            
            # Changed: Initialize ChatOpenAI instead of Google GenerativeModel
            self.llm = ChatOpenAI(model=model_name, api_key=api_key, temperature=0.0) # Set temperature to 0 for more consistent output
            print(f"DataInterpreterAgent initialized with OpenAI model: {model_name}")
        except Exception as e:
            print(f"Error initializing OpenAI model: {e}")
            self.llm = None # Set to None if initialization fails

        # Define the prompt template for the interpreter agent
        self.prompt_template = PromptTemplate.from_template(
            """
            You are an expert Formula E racing data analyst. Your task is to interpret
            the provided telemetry data for the last {num_laps} laps and identify key patterns,
            trends, and any significant anomalies.

            Focus on:
            - Speed consistency/variations
            - Throttle and braking patterns
            - Energy usage trends
            - Tire temperature behavior (front vs. rear, left vs. right)
            - Impact of weather/track conditions

            Telemetry Data (last {num_laps} laps, summarized per lap):
            {telemetry_summary}

            Based on this data, provide a concise summary of the current racing situation,
            highlighting any potential issues or opportunities.
            """
        )
        self.output_parser = StrOutputParser()

    def _summarize_telemetry_for_llm(self, telemetry_df, num_laps_to_summarize=5):
        """
        Prepares a human-readable summary of the telemetry data for the LLM.
        This function aggregates data per lap to reduce token count for the LLM.

        Args:
            telemetry_df (pd.DataFrame): The raw telemetry data.
            num_laps_to_summarize (int): The number of most recent laps to summarize.

        Returns:
            str: A formatted string summary of the telemetry data.
        """
        if telemetry_df.empty:
            return "No telemetry data available for summarization."

        # Get the latest N unique laps
        latest_laps = sorted(telemetry_df['lap'].unique(), reverse=True)[:num_laps_to_summarize]
        summary_lines = []

        for lap in sorted(latest_laps): # Sort ascending for chronological order in summary
            lap_data = telemetry_df[telemetry_df['lap'] == lap]
            if not lap_data.empty:
                avg_speed = lap_data['speed_kmh'].mean()
                avg_throttle = lap_data['throttle_percent'].mean()
                avg_braking = lap_data['braking_percent'].mean()
                total_energy_usage = lap_data['energy_usage_kwh_s'].sum() # Sum up energy usage per second over the lap
                avg_tire_temp_fl = lap_data['tire_temp_fl_c'].mean()
                avg_tire_temp_fr = lap_data['tire_temp_fr_c'].mean()
                avg_tire_temp_rl = lap_data['tire_temp_rl_c'].mean()
                avg_tire_temp_rr = lap_data['tire_temp_rr_c'].mean()
                lap_time = lap_data['lap_time_s'].dropna().iloc[0] if not lap_data['lap_time_s'].dropna().empty else "N/A"
                weather_temp = lap_data['weather_temp_c'].iloc[-1] # Last recorded weather
                track_wetness = lap_data['track_wetness'].iloc[-1] # Last recorded track wetness

                summary_lines.append(
                    f"Lap {lap} (Time: {lap_time:.2f}s): "
                    f"Avg Speed: {avg_speed:.1f}km/h, "
                    f"Avg Throttle: {avg_throttle:.1f}%, "
                    f"Avg Braking: {avg_braking:.1f}%, "
                    f"Total Energy: {total_energy_usage:.2f} kWh, "
                    f"Tire Temps (FL/FR/RL/RR): {avg_tire_temp_fl:.1f}/{avg_tire_temp_fr:.1f}/{avg_tire_temp_rl:.1f}/{avg_tire_temp_rr:.1f}°C, "
                    f"Weather: {weather_temp:.1f}°C, Track Wetness: {track_wetness:.1f}"
                )
        return "\n".join(summary_lines)

    def interpret_data(self, telemetry_df, num_laps_to_interpret=5):
        """
        Interprets the given telemetry data using the LLM.

        Args:
            telemetry_df (pd.DataFrame): The telemetry data (e.g., last N laps).
            num_laps_to_interpret (int): The number of most recent laps to summarize for the LLM.

        Returns:
            str: A human-readable interpretation of the telemetry data.
        """
        if self.llm is None:
            return "LLM not initialized. Cannot interpret data."

        telemetry_summary = self._summarize_telemetry_for_llm(telemetry_df, num_laps_to_interpret)

        # Create a LangChain chain
        chain = (
            {"telemetry_summary": RunnablePassthrough(), "num_laps": RunnablePassthrough()}
            | self.prompt_template
            | self.llm
            | self.output_parser
        )

        try:
            # Invoke the chain with the prepared inputs
            response = chain.invoke({
                "telemetry_summary": telemetry_summary,
                "num_laps": num_laps_to_interpret
            })
            return response
        except Exception as e:
            print(f"Error during LLM interpretation: {e}")
            return f"Failed to interpret data due to an internal error: {e}"

# Example usage (for testing)
if __name__ == "__main__":
    # Ensure you have a .env file with OPENAI_API_KEY set
    # and data/dummy_telemetry.csv generated.

    from utils.data_ingest import TelemetryIngest

    # Initialize data ingest
    ingest = TelemetryIngest()

    # Get the last 5 laps of data for interpretation
    last_5_laps_data = ingest.get_last_n_laps(n_laps=5)

    if not last_5_laps_data.empty:
        # Initialize the data interpreter agent
        interpreter = DataInterpreterAgent()

        # Interpret the data
        print("\n--- Interpreting the last 5 laps of telemetry data ---")
        interpretation = interpreter.interpret_data(last_5_laps_data, num_laps_to_interpret=5)
        print("\nInterpretation:")
        print(interpretation)
    else:
        print("No data available to interpret. Please check data/dummy_telemetry.csv.")
