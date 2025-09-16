import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import os
import json # For serializing/deserializing FAISS index and data

class RetrieverAgent:
    """
    The Retriever Agent stores historical telemetry data slices and
    finds similar past race scenarios using vector search (FAISS).
    """
    def __init__(self, model_name='all-MiniLM-L6-v2', index_path="retriever/faiss_index.bin", data_path="retriever/telemetry_vectors.json"):
        """
        Initializes the RetrieverAgent with a sentence transformer model and FAISS index.

        Args:
            model_name (str): The name of the sentence transformer model.
            index_path (str): Path to save/load the FAISS index.
            data_path (str): Path to save/load the associated telemetry data for the index.
        """
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.telemetry_chunks = [] # Stores the original telemetry data chunks associated with vectors
        self.index_path = index_path
        self.data_path = data_path
        self._load_index()
        print(f"RetrieverAgent initialized with model: {model_name}")

    def _load_index(self):
        """
        Loads the FAISS index and associated telemetry chunks if they exist.
        """
        if os.path.exists(self.index_path) and os.path.exists(self.data_path):
            try:
                self.index = faiss.read_index(self.index_path)
                with open(self.data_path, 'r') as f:
                    self.telemetry_chunks = json.load(f)
                print(f"Loaded FAISS index from {self.index_path} and data from {self.data_path}")
            except Exception as e:
                print(f"Error loading FAISS index or data: {e}. Starting with empty index.")
                self.index = None
                self.telemetry_chunks = []
        else:
            print("No existing FAISS index or data found. Will create a new one upon adding data.")

    def _save_index(self):
        """
        Saves the FAISS index and associated telemetry chunks.
        """
        if self.index is not None:
            os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
            faiss.write_index(self.index, self.index_path)
            with open(self.data_path, 'w') as f:
                json.dump(self.telemetry_chunks, f)
            print(f"Saved FAISS index to {self.index_path} and data to {self.data_path}")

    def _prepare_data_for_embedding(self, telemetry_df: pd.DataFrame):
        """
        Converts a DataFrame of telemetry data into a string format suitable for embedding.
        Focus on key numerical features.
        """
        # Select relevant numerical columns and convert to string
        # Exclude 'timestamp', 'lap', 'lap_progress', 'lap_time_s' as they are context, not feature for similarity
        feature_cols = [
            'speed_kmh', 'throttle_percent', 'braking_percent', 'energy_usage_kwh_s',
            'tire_temp_fl_c', 'tire_temp_fr_c', 'tire_temp_rl_c', 'tire_temp_rr_c',
            'weather_temp_c', 'weather_humidity_percent', 'track_wetness'
        ]
        
        # Ensure only numeric columns are selected and handle potential NaNs
        numeric_df = telemetry_df[feature_cols].fillna(0) # Fill NaN for embedding consistency

        # Create a descriptive string for the LLM
        description = f"Telemetry snapshot for Lap {telemetry_df['lap'].iloc[0]} (Progress: {telemetry_df['lap_progress'].iloc[0]:.2f}): "
        description += f"Speed: {numeric_df['speed_kmh'].mean():.1f} km/h, "
        description += f"Throttle: {numeric_df['throttle_percent'].mean():.1f}%, "
        description += f"Braking: {numeric_df['braking_percent'].mean():.1f}%, "
        description += f"Energy Usage: {numeric_df['energy_usage_kwh_s'].mean():.2f} kWh, "
        description += f"Avg Tire Temp: {(numeric_df['tire_temp_fl_c'].mean() + numeric_df['tire_temp_fr_c'].mean() + numeric_df['tire_temp_rl_c'].mean() + numeric_df['tire_temp_rr_c'].mean()) / 4:.1f}°C, "
        description += f"Weather Temp: {numeric_df['weather_temp_c'].iloc[-1]:.1f}°C, "
        description += f"Track Wetness: {numeric_df['track_wetness'].iloc[-1]:.1f}."
        
        return description

    def add_telemetry_chunk(self, telemetry_df: pd.DataFrame):
        """
        Adds a chunk of telemetry data to the FAISS index.
        Each chunk is converted to a descriptive string and then embedded.

        Args:
            telemetry_df (pd.DataFrame): A DataFrame representing a segment of telemetry data
                                         (e.g., data for a single lap or a few seconds).
        """
        if telemetry_df.empty:
            print("Warning: Attempted to add empty telemetry chunk.")
            return

        # Prepare a descriptive string for embedding
        text_data = self._prepare_data_for_embedding(telemetry_df)
        
        # Generate embedding
        embedding = self.model.encode([text_data])[0].astype('float32')
        
        # Initialize FAISS index if it's the first chunk
        if self.index is None:
            dimension = embedding.shape[0]
            self.index = faiss.IndexFlatL2(dimension) # L2 distance for similarity
            print(f"Initialized new FAISS index with dimension: {dimension}")
        
        # Add vector to index
        self.index.add(np.array([embedding]))
        
        # Store the original telemetry chunk (as dict for JSON serialization)
        # Convert 'timestamp' column to string before storing to avoid TypeError
        telemetry_df_copy = telemetry_df.copy()
        if 'timestamp' in telemetry_df_copy.columns:
            # FIX: Apply isoformat to each element in the Series
            telemetry_df_copy['timestamp'] = telemetry_df_copy['timestamp'].apply(lambda x: x.isoformat())
            
        self.telemetry_chunks.append({
            "text_summary": text_data,
            "original_data": telemetry_df_copy.to_dict(orient='records') # Store original data for retrieval
        })
        
        self._save_index() # Save after adding each chunk (can optimize for batch saving)
        print(f"Added telemetry chunk to index. Total chunks: {len(self.telemetry_chunks)}")

    def retrieve_similar_scenarios(self, current_telemetry_df: pd.DataFrame, k=3):
        """
        Retrieves the K most similar historical telemetry scenarios.

        Args:
            current_telemetry_df (pd.DataFrame): The current telemetry data to query against.
            k (int): The number of similar scenarios to retrieve.

        Returns:
            list: A list of dictionaries, each containing 'distance' and 'scenario_summary'
                  for the retrieved similar scenarios.
        """
        if self.index is None or self.index.ntotal == 0:
            print("FAISS index is empty. Cannot retrieve similar scenarios.")
            return []

        # Prepare current telemetry for embedding
        query_text = self._prepare_data_for_embedding(current_telemetry_df)
        query_embedding = self.model.encode([query_text])[0].astype('float32')

        # Perform search
        distances, indices = self.index.search(np.array([query_embedding]), k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1: # Ensure a valid index was found
                retrieved_chunk_summary = self.telemetry_chunks[idx]['text_summary']
                # Optionally, you can also retrieve and return the 'original_data'
                # retrieved_original_data = pd.DataFrame(self.telemetry_chunks[idx]['original_data'])
                results.append({
                    "distance": distances[0][i],
                    "scenario_summary": retrieved_chunk_summary,
                    # "original_data": retrieved_original_data # Uncomment if you need the full data
                })
        print(f"Retrieved {len(results)} similar scenarios.")
        return results

# Example Usage
if __name__ == "__main__":
    # Ensure dummy_telemetry.csv exists and is populated
    from utils.data_ingest import TelemetryIngest
    # from data.generate_dummy_telemetry import generate_dummy_telemetry
    # generate_dummy_telemetry(num_laps=20, points_per_lap=100) # Generate more data for better retrieval

    ingest = TelemetryIngest()
    retriever = RetrieverAgent()

    # --- Populate the retriever with historical data (simulate multiple races/laps) ---
    print("\n--- Populating Retriever Agent with historical telemetry ---")
    all_laps = ingest.telemetry_data['lap'].unique()
    for lap_num in all_laps:
        lap_data = ingest.get_lap_data(lap_num)
        if not lap_data.empty:
            retriever.add_telemetry_chunk(lap_data)
    print(f"Retriever populated with {len(retriever.telemetry_chunks)} historical lap chunks.")

    # --- Simulate a current race scenario and retrieve similar past scenarios ---
    print("\n--- Simulating current scenario and retrieving similar pasts ---")
    # Let's take data from a specific lap (e.g., lap 5) as our "current" scenario
    current_lap_data = ingest.get_lap_data(5)
    if not current_lap_data.empty:
        print(f"Querying for scenarios similar to Lap 5: {retriever._prepare_data_for_embedding(current_lap_data)}")
        similar_scenarios = retriever.retrieve_similar_scenarios(current_lap_data, k=3)

        if similar_scenarios:
            print("\nSimilar Historical Scenarios Found:")
            for i, scenario in enumerate(similar_scenarios):
                print(f"Scenario {i+1} (Distance: {scenario['distance']:.4f}):")
                print(f"  Summary: {scenario['scenario_summary']}")
                # print(f"  Original Data Head:\n{scenario['original_data'].head()}") # Uncomment to see full data
                print("-" * 20)
        else:
            print("No similar scenarios found.")
    else:
        print("Could not get data for current lap simulation.")

    # Test with a different lap
    print("\n--- Simulating current scenario (Lap 10) and retrieving similar pasts ---")
    current_lap_data_2 = ingest.get_lap_data(10)
    if not current_lap_data_2.empty:
        print(f"Querying for scenarios similar to Lap 10: {retriever._prepare_data_for_embedding(current_lap_data_2)}")
        similar_scenarios_2 = retriever.retrieve_similar_scenarios(current_lap_data_2, k=3)
        if similar_scenarios_2:
            print("\nSimilar Historical Scenarios Found:")
            for i, scenario in enumerate(similar_scenarios_2):
                print(f"Scenario {i+1} (Distance: {scenario['distance']:.4f}):")
                print(f"  Summary: {scenario['scenario_summary']}")
                print("-" * 20)
        else:
            print("No similar scenarios found for Lap 10.")
