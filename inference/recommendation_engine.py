"""
MODULE 3: RECOMMENDATION ENGINE
================================
Provides intelligent recommendations based on:
1. Disease detection results
2. Crop yield predictions
3. Environmental conditions

Recommendations include:
- Fertilizer suggestions
- Disease control measures
- Irrigation timing

Author: Smart AgroAI Team
Last Modified: January 2026
"""

import logging
from typing import Dict, List, Tuple

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecommendationEngine:
    """
    Intelligent recommendation system for crop management.
    Combines disease detection and yield prediction outputs.
    """
    
    def __init__(self):
        """Initialize the recommendation engine with knowledge base."""
        self.fertilizer_kb = self._init_fertilizer_knowledge()
        self.disease_control_kb = self._init_disease_control_knowledge()
        self.irrigation_kb = self._init_irrigation_knowledge()
        
        logger.info("RecommendationEngine initialized")
    
    def _init_fertilizer_knowledge(self) -> Dict:
        """
        Initialize fertilizer recommendation knowledge base.
        
        Returns:
            dict: Fertilizer recommendations for different conditions
        """
        return {
            "nitrogen_low": {
                "symptom": "Yellow leaves, stunted growth",
                "recommendations": [
                    "Apply urea (46% N) @ 50 kg/hectare",
                    "Use ammonium nitrate (33.5% N) @ 60 kg/hectare",
                    "Organic option: Apply compost or animal manure"
                ],
                "cost": "Low to Medium",
                "timeline": "Immediate"
            },
            "phosphorus_low": {
                "symptom": "Purple discoloration, poor root development",
                "recommendations": [
                    "Apply DAP (18% P) @ 25 kg/hectare",
                    "Use superphosphate (16% P) @ 30 kg/hectare",
                    "Organic option: Rock phosphate for long-term availability"
                ],
                "cost": "Low to Medium",
                "timeline": "2-3 weeks"
            },
            "potassium_low": {
                "symptom": "Leaf margin browning, weak stems",
                "recommendations": [
                    "Apply KCl (60% K) @ 30 kg/hectare",
                    "Use K2SO4 (50% K) @ 35 kg/hectare",
                    "Organic option: Wood ash @ 1000 kg/hectare"
                ],
                "cost": "Low to Medium",
                "timeline": "Immediate"
            },
            "soil_pH_low": {
                "symptom": "Acidic soil (pH < 6.0)",
                "recommendations": [
                    "Apply lime (CaCO3) @ 2 tons/hectare",
                    "Use dolomitic limestone for Mg + Ca",
                    "Plow in lime and wait 2-3 weeks before planting"
                ],
                "cost": "Medium",
                "timeline": "2-3 months"
            },
            "soil_pH_high": {
                "symptom": "Alkaline soil (pH > 8.0)",
                "recommendations": [
                    "Apply sulfur @ 500-1000 kg/hectare",
                    "Use aluminum sulfate for quick action",
                    "Incorporate organic matter to buffer soil"
                ],
                "cost": "Medium to High",
                "timeline": "3-6 months"
            }
        }
    
    def _init_disease_control_knowledge(self) -> Dict:
        """
        Initialize disease control knowledge base.
        
        Returns:
            dict: Control measures for different disease types
        """
        return {
            "fungal": {
                "diseases": ["Early Blight", "Late Blight", "Powdery Mildew", "Rust"],
                "cultural_measures": [
                    "Improve air circulation and drainage",
                    "Remove infected plant parts",
                    "Avoid overhead watering",
                    "Practice crop rotation",
                    "Use disease-resistant varieties"
                ],
                "chemical_options": [
                    "Copper fungicide (e.g., Bordeaux mixture) - spray every 7-10 days",
                    "Sulfur dust for powdery mildew",
                    "Mancozeb or Carbendazim - follow label instructions",
                    "Systemic fungicides: Tebuconazole, Propiconazole"
                ],
                "organic_options": [
                    "Neem oil spray",
                    "Sulfur-based products",
                    "Bacillus subtilis bio-fungicide"
                ]
            },
            "bacterial": {
                "diseases": ["Bacterial Leaf Spot", "Bacterial Blight", "Bacterial Wilt"],
                "cultural_measures": [
                    "Remove infected plants entirely",
                    "Avoid working in wet fields",
                    "Use clean tools and equipment",
                    "Practice long crop rotations",
                    "Use certified disease-free seeds"
                ],
                "chemical_options": [
                    "Copper compounds (e.g., Copper oxychloride) - weekly sprays",
                    "Streptomycin sulfate for severe infections",
                    "Tetracycline-based bactericides"
                ],
                "organic_options": [
                    "Copper fungicides",
                    "Trichoderma bio-agent",
                    "Plant essential oils"
                ]
            },
            "viral": {
                "diseases": ["Leaf Curl", "Mosaic", "Ring Spot"],
                "cultural_measures": [
                    "Remove infected plants (no cure available)",
                    "Control vectors (aphids, whiteflies, etc.)",
                    "Use virus-resistant varieties",
                    "Eliminate weeds as alternate hosts",
                    "Practice wide spacing for airflow"
                ],
                "chemical_options": [
                    "Insecticide spray to control vectors (e.g., Imidacloprid)",
                    "Neem oil for vector control",
                    "Note: Direct antiviral treatments not effective"
                ],
                "organic_options": [
                    "Neem oil for aphids",
                    "Yellow sticky traps",
                    "Companion planting"
                ]
            }
        }
    
    def _init_irrigation_knowledge(self) -> Dict:
        """
        Initialize irrigation recommendation knowledge base.
        
        Returns:
            dict: Irrigation recommendations for different scenarios
        """
        return {
            "low_rainfall": {
                "condition": "Rainfall < 400 mm/season",
                "recommendations": [
                    "Increase irrigation frequency to 3-4 times per week",
                    "Provide 25-30 mm water per irrigation event",
                    "Use drip irrigation for water efficiency",
                    "Mulch soil to retain moisture",
                    "Schedule early morning irrigation",
                    "Monitor soil moisture regularly"
                ],
                "crops_affected": ["Rice (needs 600-1500mm)", "Sugarcane", "Corn"]
            },
            "moderate_rainfall": {
                "condition": "Rainfall 400-800 mm/season",
                "recommendations": [
                    "Supplement with irrigation during dry spells",
                    "Irrigate 1-2 times per week based on soil moisture",
                    "Use efficient irrigation methods (drip/sprinkler)",
                    "Improve soil water retention with organic matter",
                    "Monitor weather forecasts"
                ],
                "crops_affected": ["Wheat", "Cotton", "Pulses"]
            },
            "high_rainfall": {
                "condition": "Rainfall > 800 mm/season",
                "recommendations": [
                    "Ensure proper field drainage",
                    "Avoid waterlogging - may cause root rot",
                    "Create drainage channels or raised beds",
                    "Space plants wider for airflow",
                    "Irrigate only during dry periods",
                    "Use fungicide preventatively"
                ],
                "crops_affected": ["Rice", "Jute", "Coconut"]
            },
            "water_scarce": {
                "condition": "Severe water shortage",
                "recommendations": [
                    "Use drought-resistant crop varieties",
                    "Apply mulch extensively",
                    "Reduce plant spacing (more efficient water use)",
                    "Focus on critical growth stages irrigation",
                    "Use soil moisture sensors",
                    "Consider crop substitution"
                ],
                "cost_benefit": "High"
            }
        }
    
    def get_fertilizer_recommendations(self, soil_analysis: Dict) -> List[Dict]:
        """
        Get fertilizer recommendations based on soil analysis.
        
        Args:
            soil_analysis (dict): Soil nutrients and pH
                Example: {
                    'nitrogen': 30,  # mg/kg
                    'phosphorus': 15,
                    'potassium': 200,
                    'pH': 6.8
                }
        
        Returns:
            list: Fertilizer recommendations
        """
        recommendations = []
        
        # Nitrogen recommendation (typical: 40-60 mg/kg)
        if soil_analysis.get('nitrogen', 50) < 40:
            recommendations.append(self.fertilizer_kb["nitrogen_low"])
        
        # Phosphorus recommendation (typical: 20-25 mg/kg)
        if soil_analysis.get('phosphorus', 20) < 15:
            recommendations.append(self.fertilizer_kb["phosphorus_low"])
        
        # Potassium recommendation (typical: 150-200 mg/kg)
        if soil_analysis.get('potassium', 200) < 150:
            recommendations.append(self.fertilizer_kb["potassium_low"])
        
        # pH recommendation
        soil_ph = soil_analysis.get('pH', 7.0)
        if soil_ph < 6.0:
            recommendations.append(self.fertilizer_kb["soil_pH_low"])
        elif soil_ph > 8.0:
            recommendations.append(self.fertilizer_kb["soil_pH_high"])
        
        logger.info(f"Generated {len(recommendations)} fertilizer recommendations")
        return recommendations
    
    def get_disease_control_recommendations(self, disease_result: Dict) -> Dict:
        """
        Get disease control recommendations.
        
        Args:
            disease_result (dict): Disease detection output
                Example: {
                    'disease': 'Early Blight',
                    'confidence': 0.92,
                    'severity': 'Medium'
                }
        
        Returns:
            dict: Control measures and recommendations
        """
        disease_name = disease_result.get('disease', '')
        severity = disease_result.get('severity', 'Unknown')
        confidence = disease_result.get('confidence', 0.0)
        
        # Determine disease type (fungal, bacterial, viral)
        disease_type = self._classify_disease_type(disease_name)
        
        if disease_type not in self.disease_control_kb:
            logger.warning(f"Unknown disease type: {disease_type}")
            return {"error": f"Disease control info not available for {disease_name}"}
        
        control_measures = self.disease_control_kb[disease_type]
        
        # Adjust recommendations based on severity
        urgency = "IMMEDIATE" if severity == "High" else "SOON" if severity == "Medium" else "MONITOR"
        
        recommendation = {
            "disease": disease_name,
            "disease_type": disease_type,
            "confidence": confidence,
            "severity": severity,
            "urgency": urgency,
            "cultural_measures": control_measures["cultural_measures"],
            "chemical_options": control_measures["chemical_options"] if severity != "Low" else [],
            "organic_options": control_measures["organic_options"],
            "confidence_note": "High confidence" if confidence > 0.85 else "Medium confidence" if confidence > 0.70 else "Low confidence"
        }
        
        logger.info(f"Disease control recommendations generated for {disease_name} ({urgency})")
        return recommendation
    
    def get_irrigation_recommendations(self, climate_data: Dict) -> Dict:
        """
        Get irrigation recommendations based on climate data.
        
        Args:
            climate_data (dict): Climate information
                Example: {
                    'rainfall': 300,  # mm/season
                    'temperature': 28,  # Celsius
                    'humidity': 65,  # %
                    'crop_type': 'rice'
                }
        
        Returns:
            dict: Irrigation recommendations
        """
        rainfall = climate_data.get('rainfall', 600)
        temperature = climate_data.get('temperature', 25)
        humidity = climate_data.get('humidity', 60)
        
        # Classify rainfall condition
        if rainfall < 400:
            condition = "low_rainfall"
        elif rainfall < 800:
            condition = "moderate_rainfall"
        else:
            condition = "high_rainfall"
        
        # Get base recommendation
        if rainfall < 200:
            condition = "water_scarce"
            base_rec = self.irrigation_kb[condition]
        else:
            base_rec = self.irrigation_kb[condition]
        
        # Adjust for temperature (higher temp = more water loss)
        additional_notes = []
        if temperature > 30:
            additional_notes.append("High temperature: Increase irrigation frequency")
            additional_notes.append("Apply water early morning to minimize evaporation")
        
        if humidity < 40:
            additional_notes.append("Low humidity: Increase irrigation to compensate for evaporation")
        
        recommendation = {
            "condition": base_rec["condition"],
            "rainfall_mm": rainfall,
            "recommendations": base_rec["recommendations"],
            "additional_notes": additional_notes,
            "water_requirement": self._estimate_water_requirement(rainfall, temperature),
        }
        
        logger.info(f"Irrigation recommendations generated for {condition} condition")
        return recommendation
    
    def generate_comprehensive_recommendation(
        self,
        disease_result: Dict,
        yield_prediction: Dict,
        soil_analysis: Dict,
        climate_data: Dict
    ) -> Dict:
        """
        Generate comprehensive crop management recommendations.
        
        Combines all three recommendation types into a single action plan.
        
        Args:
            disease_result (dict): Disease detection output
            yield_prediction (dict): Yield prediction output
            soil_analysis (dict): Soil nutrient analysis
            climate_data (dict): Climate and weather data
        
        Returns:
            dict: Complete action plan for farmer
        """
        
        # Get individual recommendations
        fertilizer_recs = self.get_fertilizer_recommendations(soil_analysis)
        disease_recs = self.get_disease_control_recommendations(disease_result)
        irrigation_recs = self.get_irrigation_recommendations(climate_data)
        
        # Compile comprehensive plan
        comprehensive_plan = {
            "summary": {
                "detected_disease": disease_result.get('disease', 'Unknown'),
                "predicted_yield": f"{yield_prediction.get('predicted_yield', 0):.0f} kg/hectare",
                "risk_level": yield_prediction.get('risk_level', 'Unknown'),
                "overall_recommendation": self._compute_overall_recommendation(
                    disease_result.get('severity'),
                    yield_prediction.get('risk_level'),
                    fertilizer_recs
                )
            },
            "disease_management": disease_recs,
            "fertilizer_management": fertilizer_recs,
            "irrigation_management": irrigation_recs,
            "action_priority": self._compute_action_priority(
                disease_result, yield_prediction, fertilizer_recs
            ),
            "timeline": self._generate_action_timeline(
                disease_result, fertilizer_recs, irrigation_recs
            ),
            "risk_factors": self._identify_risk_factors(
                disease_result, yield_prediction, soil_analysis, climate_data
            )
        }
        
        logger.info("Comprehensive recommendation plan generated")
        return comprehensive_plan
    
    def _classify_disease_type(self, disease_name: str) -> str:
        """Classify disease as fungal, bacterial, or viral."""
        fungal_diseases = ["blight", "mildew", "rust", "rot", "spot", "canker", "anthracnose"]
        bacterial_diseases = ["blight", "leaf spot", "wilt", "gall", "scab"]
        viral_diseases = ["leaf curl", "mosaic", "ring spot", "stripe"]
        
        disease_lower = disease_name.lower()
        
        if any(d in disease_lower for d in viral_diseases):
            return "viral"
        elif any(d in disease_lower for d in bacterial_diseases):
            if "blight" in disease_lower and any(f in disease_lower for f in ["early", "late", "potato"]):
                return "fungal"
            return "bacterial"
        else:
            return "fungal"
    
    def _estimate_water_requirement(self, rainfall: float, temperature: float) -> Dict:
        """Estimate water requirement based on climate."""
        base_water = 800 if rainfall < 400 else 600 if rainfall < 800 else 400
        
        # Adjust for temperature
        if temperature > 30:
            base_water *= 1.2
        elif temperature < 20:
            base_water *= 0.8
        
        return {
            "estimated_total": f"{base_water:.0f} mm/season",
            "irrigation_portion": f"{base_water - rainfall:.0f} mm/season",
            "note": "Adjust based on crop type and soil characteristics"
        }
    
    def _compute_overall_recommendation(self, disease_severity: str, yield_risk: str, fertilizer_recs: List) -> str:
        """Compute overall management recommendation."""
        if disease_severity == "High":
            return "URGENT: Implement immediate disease control measures"
        elif yield_risk == "high":
            return "PRIORITY: Apply recommended fertilizers and improve irrigation"
        elif len(fertilizer_recs) > 2:
            return "IMPORTANT: Address multiple nutrient deficiencies"
        else:
            return "NORMAL: Continue with regular crop management"
    
    def _compute_action_priority(self, disease_result: Dict, yield_result: Dict, fert_recs: List) -> List[str]:
        """Compute priority order of actions."""
        priorities = []
        
        if disease_result.get('severity') == 'High':
            priorities.append("1. IMMEDIATE: Disease control (high severity)")
        
        if yield_result.get('risk_level') == 'high':
            priorities.append("2. HIGH: Optimize nutrition (risk of low yield)")
        
        if len(fert_recs) > 0:
            priorities.append("3. IMPORTANT: Implement fertilizer recommendations")
        
        priorities.append("4. ROUTINE: Monitor and maintain irrigation schedule")
        
        return priorities
    
    def _generate_action_timeline(self, disease_result: Dict, fert_recs: List, irrig_recs: Dict) -> Dict:
        """Generate action timeline."""
        return {
            "immediate": [
                "Monitor plants for disease symptoms",
                "Start disease control if needed"
            ] if disease_result.get('severity') in ['Medium', 'High'] else [],
            "this_week": [
                f"Apply fertilizers ({len(fert_recs)} recommendations found)" if fert_recs else "",
                "Adjust irrigation based on rainfall forecast"
            ],
            "next_2_weeks": [
                "Re-assess disease status",
                "Check soil moisture",
                "Monitor for pest activity"
            ],
            "monthly": [
                "Re-test soil nutrients",
                "Assess yield indicators",
                "Plan for next season"
            ]
        }
    
    def _identify_risk_factors(self, disease_result: Dict, yield_result: Dict, soil_analysis: Dict, climate_data: Dict) -> List[str]:
        """Identify risk factors for the crop."""
        risks = []
        
        if disease_result.get('confidence', 0) > 0.8:
            risks.append(f"High-confidence disease detection: {disease_result.get('disease')}")
        
        if yield_result.get('risk_level') == 'high':
            risks.append("Predicted yield is significantly below average")
        
        if soil_analysis.get('nitrogen', 50) < 40:
            risks.append("Low soil nitrogen may limit crop growth")
        
        if climate_data.get('rainfall', 600) < 400:
            risks.append("Insufficient rainfall - irrigation required")
        
        if climate_data.get('temperature', 25) > 35:
            risks.append("High temperature - water stress possible")
        
        return risks if risks else ["No major risk factors identified"]


# ============================================================================
# EXAMPLE USAGE
# ============================================================================
def example_recommendation_engine():
    """
    Example: Generate comprehensive recommendations
    """
    print("\n" + "="*80)
    print("RECOMMENDATION ENGINE - EXAMPLE USAGE")
    print("="*80)
    
    engine = RecommendationEngine()
    
    # Example inputs
    disease_result = {
        'disease': 'Early Blight',
        'confidence': 0.92,
        'severity': 'Medium'
    }
    
    yield_prediction = {
        'predicted_yield': 4800,
        'risk_level': 'medium',
        'confidence': 0.85
    }
    
    soil_analysis = {
        'nitrogen': 35,
        'phosphorus': 18,
        'potassium': 180,
        'pH': 6.5
    }
    
    climate_data = {
        'rainfall': 350,
        'temperature': 28,
        'humidity': 65,
        'crop_type': 'potato'
    }
    
    # Generate comprehensive recommendation
    recommendations = engine.generate_comprehensive_recommendation(
        disease_result, yield_prediction, soil_analysis, climate_data
    )
    
    # Display results
    import json
    print("\nGenerated Recommendations:")
    print(json.dumps(recommendations, indent=2, default=str))


if __name__ == "__main__":
    example_recommendation_engine()
