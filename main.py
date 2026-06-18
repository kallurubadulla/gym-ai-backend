import os
from pathlib import Path
from typing import List, Union
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

try:
    client = genai.Client()
except Exception as e:
    print(f"CRITICAL: Failed to initialize Gemini client: {e}")

app = FastAPI(title="Gym AI Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class UserProfile(BaseModel):
    goal: str
    experience_level: str
    days_per_week: int
    equipment: List[str]
    workout_place: str
    weight_kg: Union[float, str]
    height_cm: Union[float, str]

    @field_validator('weight_kg', 'height_cm', mode='before')
    @classmethod
    def convert_to_float(cls, value):
        if isinstance(value, str):
            if value.strip() == '':
                return 0.0
            return float(value)
        return value

class ExerciseItem(BaseModel):
    name: str = Field(description="Name of the physical exercise")
    sets: int = Field(description="Number of target sets")
    reps: str = Field(description="Target reps range or duration code")

class WorkoutDay(BaseModel):
    day_name: str = Field(description="Name of the operational split day, e.g., 'Monday: Push Day'")
    focus: str = Field(description="Target primary muscle groups")
    exercises: List[ExerciseItem] = Field(description="List of exercises assigned to this split day")

class MacroSplit(BaseModel):
    label: str = Field(description="Macro name, e.g., 'Protein', 'Carbohydrates', 'Fats'")
    target_g: int = Field(description="Calculated target amount in grams")
    percentage: int = Field(description="Macro allocation percentage split level")

class GymRoutineSchema(BaseModel):
    bmi_assessment: str = Field(description="A brief 1-sentence analytical medical evaluation of their current BMI status")
    split_title: str = Field(description="Overall routine program layout title name")
    overview: str = Field(description="A brief coaching overview advice statement")
    total_daily_calories_target: int = Field(description="Calculated net baseline total daily calorie target intake number")
    macro_distribution_table: List[MacroSplit] = Field(description="The complete baseline target macro distribution structure rows")
    workout_table: List[WorkoutDay] = Field(description="The formal clean day-by-day workout tracking schedule split layout")

@app.post("/api/generate-routine")
async def generate_routine(profile: UserProfile):
    try:
        w = float(profile.weight_kg)
        h = float(profile.height_cm)
        
        if h <= 0 or w <= 0:
            raise ValueError("Biometric inputs must be positive numbers.")
            
        height_m = h / 100
        bmi = round(w / (height_m ** 2), 1)
        
        bmi_status = "Normal weight"
        if bmi < 18.5: bmi_status = "Underweight"
        elif 25 <= bmi < 29.9: bmi_status = "Overweight"
        elif bmi >= 30: bmi_status = "Obesity"

        suggested_water_liters = round((w * 0.035), 1)

        selected_equipment = [eq for eq in profile.equipment if eq.strip()]
        
        if "Bodyweight" in selected_equipment or not selected_equipment:
            equipment_rule = """
            CRITICAL EQUIPMENT CONSTRAINT: The user is utilizing 100% pure BODYWEIGHT movements only.
            - You are strictly FORBIDDEN from mentioning barbells, dumbbells, cables, plates, or any gym selectorized machinery (e.g. Lat Pulldown Machine, Leg Press Machine, Leg Extension Machine, Seated Cable Row).
            - Every single exercise entry in the workout table must be a calisthenics or bodyweight movement (e.g., Push-ups, Pull-ups, Bodyweight Squats, Dips, Inverted Rows, Planks, Pike Push-ups).
            """
        else:
            equipment_rule = f"""
            EQUIPMENT CONSTRAINT: The user has access ONLY to the following specific tools: {', '.join(selected_equipment)}.
            - You may design exercises using these listed items and general bodyweight variations.
            - Do not include any commercial machinery types or alternate weight systems not checked in that list.
            """

        location_instruction = (
            f"The training setting is HOME. {equipment_rule}"
            if profile.workout_place == "Home" else 
            f"The training setting is a GYM. {equipment_rule}"
        )

        # 🌟 FIXED: Removed all references to diet matrices from prompt string completely
        prompt = f"""
        You are an elite dual-certified personal trainer and sports scientist. 
        Create a comprehensive workout split table matrix and calorie profile for this biometric profile:
        - Profile: Weight is {w}kg, Height is {h}cm. Computed BMI is {bmi} ({bmi_status}).
        - Calculated Target Hydration: {suggested_water_liters} Liters/day.
        - Fitness Objective Goal Target: {profile.goal}
        - Current Experience Level: {profile.experience_level}
        - Weekly Frequency: {profile.days_per_week} Days/Week
        - Training Location Setting: {profile.workout_place}
        
        {location_instruction}
        
        Structural Requirements:
        - CRITICAL: Do not use any icons, shapes, stars, houses, or emojis anywhere in response parameters. Everything must be purely clean textual content.
        - Calculate a specific, accurate daily calorie target and matching macro distribution table split for their goal of '{profile.goal}'.
        """
        
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GymRoutineSchema,
                temperature=0.1
            ),
        )
        
        import json
        result_data = json.loads(response.text)
        
        result_data["calculated_bmi"] = bmi
        result_data["bmi_status"] = bmi_status
        result_data["water_target_liters"] = suggested_water_liters
        
        return result_data

    except Exception as e:
        print(f"\n❌ STRUCTURED API ERROR: {e}\n")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8080, reload=True)