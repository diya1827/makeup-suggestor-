from deepface import DeepFace
import logging

skin_map = {
    'white': 'fair',
    'black': 'deep',
    'asian': 'light-medium',
    'indian': 'medium',
    'latino hispanic': 'medium-tan',
    'middle eastern': 'olive'
}

def analyze_skin_tone(image_path):
    try:
        analysis = DeepFace.analyze(img_path=image_path, actions=["race"], enforce_detection=False)[0]
        raw_skin = analysis.get("dominant_race", "").lower()
        return skin_map.get(raw_skin, "medium")
    except Exception as e:
        logging.warning(f"DeepFace error: {e}")
        return "medium"
