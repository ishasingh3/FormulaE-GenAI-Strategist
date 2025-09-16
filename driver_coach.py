import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser

# Load environment variables from .env file
load_dotenv()

class StrategyRecommendation(BaseModel):
    """Structured output for driver and engineer recommendations."""
    strategy_name: str = Field(description="Name of the recommended strategy.")
    key_tip_for_driver: str = Field(description="A concise, actionable tip for the driver.")
    mindset_for_driver: str = Field(description="Recommended psychological mindset for the driver (e.g., aggressive, defensive, balanced).")
    engineer_notes: str = Field(description="Technical notes or adjustments for the race engineers.")
    justification: str = Field(description="Brief explanation of why this strategy is recommended, considering risks and past scenarios.")
    potential_impact: str = Field(description="Predicted impact of following this recommendation (e.g., 'gain 0.2s per lap', 'conserve 5% energy').")

class DriverCoachAgent:
    """
    The Driver Coach Agent synthesizes all inputs from other agents
    to generate personalized, human-readable strategy recommendations
    for drivers and engineers.
    """
    def __init__(self, model_name="gpt-4o"): # Default model to gpt-4o for OpenAI
        """
        Initializes the DriverCoachAgent with an LLM and a structured output parser.

        Args:
            model_name (str): The name of the OpenAI model to use.
        """
        try:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment variables. Please set it in your .env file.")
            
            self.llm = ChatOpenAI(model=model_name, api_key=api_key, temperature=0.5) # Moderate temperature for balanced creativity and structure
            self.parser = JsonOutputParser(pydantic_object=StrategyRecommendation)
            print(f"DriverCoachAgent initialized with OpenAI model: {model_name}")
        except Exception as e:
            print(f"Error initializing OpenAI model for DriverCoachAgent: {e}")
            self.llm = None

        # Define the prompt template for the driver coach agent
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "You are an experienced Formula E driver coach and race engineer. Your goal is to synthesize all provided information into a single, actionable, human-readable strategy recommendation for the driver and technical notes for the engineers. Your output must be in JSON format, adhering to the specified schema."),
                ("human", """
                Current Data Interpretation:
                {data_interpretation}

                Proposed Racing Strategies (from Strategy Planner):
                {proposed_strategies}

                Risk Assessment (from Risk Evaluator):
                {risk_assessment}

                Similar Past Race Scenarios (from Retriever):
                {similar_past_scenarios}

                Based on all this information, recommend the SINGLE BEST strategy.
                Provide a concise key tip and mindset for the driver, and specific notes for the engineers.
                Justify your recommendation by briefly referencing the data, risks, and past scenarios.
                Also, state the potential impact of following this recommendation.

                {format_instructions}
                """)
            ]
        )
        self.chain = self.prompt_template | self.llm | self.parser

    def generate_recommendation(self, data_interpretation: str, proposed_strategies: str, risk_assessment: str, similar_past_scenarios: list):
        """
        Generates a comprehensive strategy recommendation for the driver and engineers.

        Args:
            data_interpretation (str): Summary from Data Interpreter Agent.
            proposed_strategies (str): Strategies from Strategy Planner Agent.
            risk_assessment (str): Risk evaluation from Risk Evaluator Agent.
            similar_past_scenarios (list): List of similar scenarios from Retriever Agent.

        Returns:
            dict: A dictionary containing the structured strategy recommendation.
                  Returns an error message string if LLM is not initialized or an error occurs.
        """
        if self.llm is None:
            return {"error": "LLM not initialized. Cannot generate recommendation."}

        # Convert similar_past_scenarios list to a readable string for the LLM
        past_scenarios_str = "No similar past scenarios found."
        if similar_past_scenarios:
            past_scenarios_str = "\n".join([
                f"- Scenario (Distance: {s['distance']:.4f}): {s['scenario_summary']}"
                for s in similar_past_scenarios
            ])

        try:
            response = self.chain.invoke({
                "data_interpretation": data_interpretation,
                "proposed_strategies": proposed_strategies,
                "risk_assessment": risk_assessment,
                "similar_past_scenarios": past_scenarios_str,
                "format_instructions": self.parser.get_format_instructions()
            })
            return response
        except Exception as e:
            print(f"Error during LLM recommendation generation: {e}")
            return {"error": f"Failed to generate recommendation due to an internal error: {e}"}

# Example Usage
if __name__ == "__main__":
    # Ensure you have a .env file with OPENAI_API_KEY set
    # and data/dummy_telemetry.csv generated.
    # Also, ensure retriever/faiss_index.bin and retriever/telemetry_vectors.json are populated
    # by running the RetrieverAgent example first.

    from utils.data_ingest import TelemetryIngest
    from agents.data_interpreter import DataInterpreterAgent
    from agents.strategy_planner import StrategyPlannerAgent
    from agents.risk_evaluator import RiskEvaluatorAgent
    from retriever.retriever_agent import RetrieverAgent

    # Initialize data ingest
    ingest = TelemetryIngest()
    last_5_laps_data = ingest.get_last_n_laps(n_laps=5)

    if not last_5_laps_data.empty:
        # Initialize agents and get their outputs
        interpreter = DataInterpreterAgent()
        interpretation = interpreter.interpret_data(last_5_laps_data, num_laps_to_interpret=5)
        
        planner = StrategyPlannerAgent()
        strategies = planner.generate_strategies(interpretation)
        
        risk_evaluator = RiskEvaluatorAgent()
        risk_assessment = risk_evaluator.evaluate_risks(strategies, interpretation)
        
        retriever = RetrieverAgent()
        # Ensure retriever is populated for meaningful results
        all_laps = ingest.telemetry_data['lap'].unique()
        for lap_num in all_laps:
            lap_data = ingest.get_lap_data(lap_num)
            if not lap_data.empty:
                retriever.add_telemetry_chunk(lap_data)
        
        similar_scenarios = retriever.retrieve_similar_scenarios(last_5_laps_data.iloc[-1:], k=2) # Query with last data point

        # Initialize the driver coach agent
        coach = DriverCoachAgent()

        # Generate the final recommendation
        print("\n--- Generating Final Driver/Engineer Recommendation ---")
        recommendation = coach.generate_recommendation(interpretation, strategies, risk_assessment, similar_scenarios)
        
        print("\nFinal Recommendation:")
        if isinstance(recommendation, dict) and "error" not in recommendation:
            print(f"Strategy: {recommendation.get('strategy_name')}")
            print(f"Driver Tip: {recommendation.get('key_tip_for_driver')}")
            print(f"Driver Mindset: {recommendation.get('mindset_for_driver')}")
            print(f"Engineer Notes: {recommendation.get('engineer_notes')}")
            print(f"Justification: {recommendation.get('justification')}")
            print(f"Potential Impact: {recommendation.get('potential_impact')}")
        else:
            print(recommendation)
    else:
        print("No data available to generate recommendation. Please check data/dummy_telemetry.csv.")
