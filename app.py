import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import streamlit as st
import pandas as pd
import plotly.express as px
import time
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import all agents and utilities
from utils.data_ingest import TelemetryIngest
from agents.data_interpreter import DataInterpreterAgent
from agents.strategy_planner import StrategyPlannerAgent
from agents.risk_evaluator import RiskEvaluatorAgent
from retriever.retriever_agent import RetrieverAgent
from agents.driver_coach import DriverCoachAgent

# --- Streamlit App Configuration ---
st.set_page_config(layout="wide", page_title="Formula E GenAI Race Strategist")

st.title("🏎️ Formula E GenAI Race Strategist")
st.markdown("---")

# --- Initialize Agents (once per session) ---
@st.cache_resource
def initialize_agents():
    """Initializes all agents and telemetry ingest, caching them."""
    print("Initializing agents for Streamlit...")
    ingest = TelemetryIngest()
    interpreter = DataInterpreterAgent()
    planner = StrategyPlannerAgent()
    risk_evaluator = RiskEvaluatorAgent()
    retriever = RetrieverAgent()
    coach = DriverCoachAgent()
    print("Agents initialized.")
    return ingest, interpreter, planner, risk_evaluator, retriever, coach

ingest, interpreter, planner, risk_evaluator, retriever, coach = initialize_agents()

# Check if agents initialized successfully
if any(agent.llm is None for agent in [interpreter, planner, risk_evaluator, coach]):
    st.error("One or more LLM agents failed to initialize. Please check your `OPENAI_API_KEY` in the `.env` file and ensure it's valid.")
    st.stop() # Stop the app if LLMs are not ready

# --- Session State for Simulation Control ---
if 'current_lap_index' not in st.session_state:
    st.session_state.current_lap_index = 0
if 'simulation_running' not in st.session_state:
    st.session_state.simulation_running = False
if 'telemetry_history' not in st.session_state:
    st.session_state.telemetry_history = pd.DataFrame()
if 'last_interpretation_lap' not in st.session_state:
    st.session_state.last_interpretation_lap = 0
if 'interpretation_results' not in st.session_state:
    st.session_state.interpretation_results = ""
if 'strategy_results' not in st.session_state:
    st.session_state.strategy_results = ""
if 'risk_results' not in st.session_state:
    st.session_state.risk_results = ""
if 'retriever_results' not in st.session_state:
    st.session_state.retriever_results = []
if 'coach_recommendation' not in st.session_state:
    st.session_state.coach_recommendation = {}

# --- Sidebar Controls ---
st.sidebar.header("Simulation Controls")
interpretation_interval_laps = st.sidebar.slider("Interpret & Plan Every N Laps", 1, 10, 3)
simulation_speed = st.sidebar.slider("Simulation Speed (points/sec)", 1, 50, 10)

col_start, col_stop, col_reset = st.sidebar.columns(3)

if col_start.button("Start Simulation"):
    st.session_state.simulation_running = True
    st.session_state.current_lap_index = 0
    st.session_state.telemetry_history = pd.DataFrame()
    st.session_state.last_interpretation_lap = 0
    st.session_state.interpretation_results = ""
    st.session_state.strategy_results = ""
    st.session_state.risk_results = ""
    st.session_state.retriever_results = []
    st.session_state.coach_recommendation = {}
    st.rerun()

if col_stop.button("Stop Simulation"):
    st.session_state.simulation_running = False
    st.rerun()

if col_reset.button("Reset Data"):
    st.session_state.simulation_running = False
    st.session_state.current_lap_index = 0
    st.session_state.telemetry_history = pd.DataFrame()
    st.session_state.last_interpretation_lap = 0
    st.session_state.interpretation_results = ""
    st.session_state.strategy_results = ""
    st.session_state.risk_results = ""
    st.session_state.retriever_results = []
    st.session_state.coach_recommendation = {}
    # Re-initialize agents to clear any internal state like memory/index
    initialize_agents.clear()
    ingest, interpreter, planner, risk_evaluator, retriever, coach = initialize_agents()
    st.success("Simulation data and agents reset!")
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.info("The simulation will process telemetry data lap by lap. At the end of every N laps (configurable), the GenAI agents will activate to provide insights and recommendations.")

# --- Main Dashboard Layout ---
tab_telemetry, tab_insights, tab_agents_raw = st.tabs(["Telemetry Overview", "GenAI Insights", "Raw Agent Outputs"])

with tab_telemetry:
    st.header("Real-time Telemetry Data")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Speed (km/h) Over Time")
        speed_chart = st.line_chart(pd.DataFrame({'speed_kmh': []}))
    with col2:
        st.subheader("Energy Usage (kWh/s) Over Time")
        energy_chart = st.line_chart(pd.DataFrame({'energy_usage_kwh_s': []}))

    st.subheader("Current Lap Data")
    current_data_placeholder = st.empty() # Placeholder for latest data point

with tab_insights:
    st.header("GenAI Strategic Insights")
    st.subheader("Driver/Engineer Recommendation")
    coach_recommendation_placeholder = st.empty()
    
    st.subheader("Similar Past Scenarios")
    retriever_placeholder = st.empty()

with tab_agents_raw:
    st.header("Raw Agent Outputs")
    st.subheader("Data Interpreter Summary")
    interpreter_placeholder = st.empty()
    st.subheader("Strategy Planner Recommendations")
    planner_placeholder = st.empty()
    st.subheader("Risk Evaluator Assessment")
    risk_evaluator_placeholder = st.empty()


# --- Simulation Loop ---
if st.session_state.simulation_running:
    progress_bar = st.progress(0, text="Simulating race progress...")
    
    total_data_points = len(ingest.telemetry_data)
    
    # Populate retriever with all historical data at the start (or once)
    if retriever.index is None or retriever.index.ntotal == 0:
        with st.spinner("Populating historical data for Retriever Agent..."):
            all_laps_for_retriever = ingest.telemetry_data['lap'].unique()
            for lap_num in all_laps_for_retriever:
                lap_data = ingest.get_lap_data(lap_num)
                if not lap_data.empty:
                    retriever.add_telemetry_chunk(lap_data)
            st.success(f"Retriever populated with {len(retriever.telemetry_chunks)} historical lap chunks.")

    # Main simulation loop
    for i in range(st.session_state.current_lap_index, total_data_points):
        latest_data_point = ingest.telemetry_data.iloc[i:i+1]
        
        if latest_data_point.empty:
            st.warning("End of telemetry data reached.")
            st.session_state.simulation_running = False
            break

        st.session_state.telemetry_history = pd.concat([st.session_state.telemetry_history, latest_data_point], ignore_index=True)
        
        # Update charts
        speed_chart.add_rows(latest_data_point[['speed_kmh']])
        energy_chart.add_rows(latest_data_point[['energy_usage_kwh_s']])
        
        # Update current data display
        current_data_placeholder.dataframe(latest_data_point.drop(columns=['timestamp']), use_container_width=True)

        current_lap = int(latest_data_point['lap'].iloc[0])
        lap_progress = latest_data_point['lap_progress'].iloc[0]

        # Trigger agents at the end of every N laps
        if lap_progress >= 0.99 and current_lap != st.session_state.last_interpretation_lap and (current_lap % interpretation_interval_laps == 0 or current_lap == 1):
            st.session_state.last_interpretation_lap = current_lap
            # Changed the icon from '🧠' to a simple '💡'
            st.toast(f"End of Lap {current_lap}! Running GenAI agents...", icon="💡")
            
            # Get data for interpretation (last N laps)
            laps_for_agents = ingest.get_last_n_laps(n_laps=interpretation_interval_laps)
            
            if not laps_for_agents.empty:
                with st.spinner("Data Interpreter analyzing..."):
                    st.session_state.interpretation_results = interpreter.interpret_data(laps_for_agents, num_laps_to_interpret=interpretation_interval_laps)
                    interpreter_placeholder.markdown(st.session_state.interpretation_results)

                with st.spinner("Strategy Planner devising tactics..."):
                    st.session_state.strategy_results = planner.generate_strategies(st.session_state.interpretation_results)
                    planner_placeholder.markdown(st.session_state.strategy_results)

                with st.spinner("Risk Evaluator assessing..."):
                    st.session_state.risk_results = risk_evaluator.evaluate_risks(st.session_state.strategy_results, st.session_state.interpretation_results)
                    risk_evaluator_placeholder.markdown(st.session_state.risk_results)
                
                with st.spinner("Retriever finding similar scenarios..."):
                    # Use the latest data point or current lap data for retrieval query
                    st.session_state.retriever_results = retriever.retrieve_similar_scenarios(latest_data_point, k=3)
                    retriever_display_str = "No similar scenarios found."
                    if st.session_state.retriever_results:
                        retriever_display_str = "\n".join([
                            f"- **Scenario (Distance: {s['distance']:.4f}):** {s['scenario_summary']}"
                            for s in st.session_state.retriever_results
                        ])
                    retriever_placeholder.markdown(retriever_display_str)

                with st.spinner("Driver Coach synthesizing recommendation..."):
                    st.session_state.coach_recommendation = coach.generate_recommendation(
                        st.session_state.interpretation_results,
                        st.session_state.strategy_results,
                        st.session_state.risk_results,
                        st.session_state.retriever_results
                    )
                    if isinstance(st.session_state.coach_recommendation, dict) and "error" not in st.session_state.coach_recommendation:
                        coach_recommendation_placeholder.markdown(
                            f"#### Best Strategy: {st.session_state.coach_recommendation.get('strategy_name', 'N/A')}\n"
                            f"- **Driver Tip:** {st.session_state.coach_recommendation.get('key_tip_for_driver', 'N/A')}\n"
                            f"- **Driver Mindset:** {st.session_state.coach_recommendation.get('mindset_for_driver', 'N/A')}\n"
                            f"- **Engineer Notes:** {st.session_state.coach_recommendation.get('engineer_notes', 'N/A')}\n"
                            f"- **Justification:** {st.session_state.coach_recommendation.get('justification', 'N/A')}\n"
                            f"- **Potential Impact:** {st.session_state.coach_recommendation.get('potential_impact', 'N/A')}"
                        )
                    else:
                        coach_recommendation_placeholder.error(f"Error generating recommendation: {st.session_state.coach_recommendation.get('error', 'Unknown error')}")

                st.toast("GenAI insights updated!", icon="✨")
                
            else:
                st.warning("Not enough data for agents to process yet.")

        st.session_state.current_lap_index = i + 1
        progress_bar.progress(min(100, int((st.session_state.current_lap_index / total_data_points) * 100)), text=f"Processing data point {st.session_state.current_lap_index}/{total_data_points}")
        time.sleep(1 / simulation_speed) # Control simulation speed
        st.rerun()

    st.session_state.simulation_running = False
    progress_bar.progress(100, text="Simulation Complete!")
    st.success("Race simulation finished!")

# Display final states if simulation stopped
if not st.session_state.simulation_running:
    interpreter_placeholder.markdown(st.session_state.interpretation_results)
    planner_placeholder.markdown(st.session_state.strategy_results)
    risk_evaluator_placeholder.markdown(st.session_state.risk_results)
    
    retriever_display_str = "No similar scenarios found."
    if st.session_state.retriever_results:
        retriever_display_str = "\n".join([
            f"- **Scenario (Distance: {s['distance']:.4f}):** {s['scenario_summary']}"
            for s in st.session_state.retriever_results
        ])
    retriever_placeholder.markdown(retriever_display_str)

    if isinstance(st.session_state.coach_recommendation, dict) and "error" not in st.session_state.coach_recommendation:
        coach_recommendation_placeholder.markdown(
            f"#### Best Strategy: {st.session_state.coach_recommendation.get('strategy_name', 'N/A')}\n"
            f"- **Driver Tip:** {st.session_state.coach_recommendation.get('key_tip_for_driver', 'N/A')}\n"
            f"- **Driver Mindset:** {st.session_state.coach_recommendation.get('mindset_for_driver', 'N/A')}\n"
            f"- **Engineer Notes:** {st.session_state.coach_recommendation.get('engineer_notes', 'N/A')}\n"
            f"- **Justification:** {st.session_state.coach_recommendation.get('justification', 'N/A')}\n"
            f"- **Potential Impact:** {st.session_state.coach_recommendation.get('potential_impact', 'N/A')}"
        )
    elif st.session_state.coach_recommendation: # If it's an error dict
        coach_recommendation_placeholder.error(f"Error generating recommendation: {st.session_state.coach_recommendation.get('error', 'Unknown error')}")

    # Display full telemetry history if available
    if not st.session_state.telemetry_history.empty:
        # Update charts with full history
        speed_chart.line_chart(st.session_state.telemetry_history[['speed_kmh']])
        energy_chart.line_chart(st.session_state.telemetry_history[['energy_usage_kwh_s']])
        st.subheader("Full Telemetry History")
        st.dataframe(st.session_state.telemetry_history, use_container_width=True)
