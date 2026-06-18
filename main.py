import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from dotenv import load_dotenv

# Load local environment variables (for local testing, safely ignored on Render)
load_dotenv()

# 1. Initialize FastAPI Server
app = FastAPI(title="Biometric Workout System Engine API")

# 2. Configure Global CORS Production Access Policies 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows your Vercel frontend domain to query across the web
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Initialize the Gemini Cloud AI Client
# This dynamically reads the secret token we injected into your Render dashboard panel
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable is missing!")

client = genai.Client(api_key=api_key)

# 4. Define Inbound Request Validation Schemas
class BiometricData(BaseModel):
    trainingEnvironment: str  # e.g., "Full Gym" or "Home Workout"
    weight: float
    height: float
    fitnessGoal: str          # e.g., "Fat Loss"
    experienceLevel: str
    weeklyFrequency: int
    equipmentArsenal: list[str]

# 5. Core Operational Endpoints
@app.get("/")
def root_check():
    return {"status": "healthy", "engine": "FastAPI Core running on Render"}

@app.post("/api/generate-routine")
async def generate_workout_routine(data: BiometricData):
    try:
        # Construct the specialized structural generation prompt instruction string
        prompt = f"""
        You are an elite fitness architect. Design a highly structural, professional weekly workout routine based strictly on these specific metrics:
        - Environment: {data.trainingEnvironment}
        - Current Metrics: Weight {data.weight} KG, Height {data.height} CM
        - Target Focus Goal: {data.fitnessGoal}
        - Target Experience Baseline: {data.experienceLevel}
        - Target Commits: {data.weeklyFrequency} Training Days per week
        - Available Target Arsenal: {", ".join(data.equipmentArsenal) if data.equipmentArsenal else "Bodyweight Only"}
        
        Provide a detailed breakdown of workouts per day, including target exercises, sets, reps, and precise rest configurations.
        """
        
        # Dispatch processing request down to Gemini's lightning-fast processing model
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
        )
        
        if not response.text:
            raise HTTPException(status_code=500, detail="Gemini Engine returned an empty response string layer.")
            
        return {"routine": response.text}
        
    except Exception as e:
        # Fallback tracking if something breaks midway inside the execution cycle
        raise HTTPException(status_code=500, detail=f"Internal Core Execution Fault: {str(e)}")