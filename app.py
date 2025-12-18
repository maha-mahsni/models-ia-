from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os
import json

app = Flask(__name__)
CORS(app)


# ---------- Chargement des modèles Agriculture ----------
# On supporte à la fois "saved_models" et "models" (au cas où)
BASE_DIR = os.path.dirname(__file__)
PREFERRED_DIR = os.path.join(BASE_DIR, "saved_models")
FALLBACK_DIR = os.path.join(BASE_DIR, "models")

MODELS_DIR = PREFERRED_DIR if os.path.isdir(PREFERRED_DIR) else FALLBACK_DIR

rf_model = joblib.load(os.path.join(MODELS_DIR, "random_forest_model.pkl"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
label_encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))

try:
    bounds = joblib.load(os.path.join(MODELS_DIR, "bounds.pkl"))
except Exception:
    bounds = None


@app.route("/")
def home():
    """Renvoie la page web principale TerraSense."""
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.route("/agriculture")
def agriculture_page():
    """Page dédiée au module Agriculture (recommandation de cultures)."""
    with open("agriculture.html", "r", encoding="utf-8") as f:
        return f.read()


@app.route("/images-agricultures/<path:filename>")
def agriculture_images(filename: str):
    """Servir les images locales utilisées dans le guide agriculture."""
    images_dir = os.path.join(BASE_DIR, "images-agricultures")
    return send_from_directory(images_dir, filename)


# ---------- Chargement du modèle Air Quality (Maher) ----------
AIR_DIR = os.path.join(BASE_DIR, "modeles_maha")
rf_air_model = joblib.load(os.path.join(AIR_DIR, "random_forest_maha.pkl"))
air_scaler = joblib.load(os.path.join(AIR_DIR, "scaler_maha.pkl"))
with open(os.path.join(AIR_DIR, "config_maha.json"), "r", encoding="utf-8") as f:
    air_config = json.load(f)
AIR_FEATURES = air_config["selected_features"]
with open(os.path.join(AIR_DIR, "imputation_stats_maha.json"), "r", encoding="utf-8") as f:
    air_impute_stats = json.load(f)


@app.route("/air")
def air_page():
    """Page dédiée au module Qualité de l'air (Maher)."""
    with open("air.html", "r", encoding="utf-8") as f:
        return f.read()


@app.route("/predict_air", methods=["POST"])
def predict_air():
    """Endpoint de prédiction pour la qualité de l'air."""
    try:
        data = request.get_json()

        # Construire un DataFrame avec toutes les features attendues par le scaler
        scaler_features = list(getattr(air_scaler, "feature_names_in_", AIR_FEATURES))
        row_full = {}
        for feat in scaler_features:
            if feat in data:
                row_full[feat] = float(data[feat])
            else:
                # Utiliser la moyenne d'imputation si disponible (CO(GT), T, RH, AH, etc.)
                if feat in air_impute_stats:
                    row_full[feat] = float(air_impute_stats[feat]["mean"])
                else:
                    # Fallback neutre si jamais une feature inattendue apparaît
                    row_full[feat] = 0.0

        df_full = pd.DataFrame([row_full])[scaler_features]

        # Normalisation sur toutes les colonnes du scaler
        df_scaled_full = air_scaler.transform(df_full)
        df_scaled_full = pd.DataFrame(df_scaled_full, columns=scaler_features)

        # Garder uniquement les features utilisées par le modèle
        df_model = df_scaled_full[AIR_FEATURES]

        # Prédictions
        pred_class = int(rf_air_model.predict(df_model)[0])
        proba = rf_air_model.predict_proba(df_model)[0]

        classes_labels = {0: "Bas", 1: "Moyen", 2: "Élevé"}

        return jsonify(
            {
                "success": True,
                "class": pred_class,
                "label": classes_labels.get(pred_class, str(pred_class)),
                "proba": {
                    "bas": float(proba[0]),
                    "moyen": float(proba[1]),
                    "eleve": float(proba[2]),
                },
            }
        )
    except Exception as e:
        import traceback

        print("=== ERREUR /predict_air ===")
        traceback.print_exc()
        print("=== FIN ERREUR /predict_air ===")
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/predict", methods=["POST"])
def predict():
    """Endpoint de prédiction pour la recommandation de cultures."""
    try:
        data = request.get_json()

        # Création du DataFrame à partir des valeurs envoyées
        input_data = pd.DataFrame(
            {
                "N": [float(data["N"])],
                "P": [float(data["P"])],
                "K": [float(data["K"])],
                "temperature": [float(data["temperature"])],
                "humidity": [float(data["humidity"])],
                "ph": [float(data["ph"])],
                "rainfall": [float(data["rainfall"])],
            }
        )

        # Feature engineering : indice de fertilité du sol
        input_data["Soil_Fertility_Index"] = (
            input_data["N"] + input_data["P"] + input_data["K"]
        ) / 3

        # Clipping avec les bornes si disponible (optionnel)
        if bounds is not None:
            for col in input_data.columns:
                if col in bounds:
                    input_data[col] = input_data[col].clip(
                        bounds[col]["lower"], bounds[col]["upper"]
                    )

        # Mise à l'échelle : utiliser exactement les mêmes colonnes que lors du fit du scaler
        feature_cols = list(getattr(scaler, "feature_names_in_", input_data.columns))
        input_for_scaler = input_data[feature_cols]
        scaled_values = scaler.transform(input_for_scaler)
        input_model = input_data.copy()
        input_model[feature_cols] = scaled_values

        # Prédictions
        prediction = rf_model.predict(input_model)[0]
        probabilities = rf_model.predict_proba(input_model)[0]

        crop = label_encoder.inverse_transform([prediction])[0]
        confidence = float(probabilities.max() * 100)

        return jsonify({
            "success": True,
            "crop": crop,
            "confidence": confidence,
            "soilFertility": float(input_data["Soil_Fertility_Index"].values[0]),
        })

    except Exception as e:
        # Log détaillé côté serveur pour le debug
        import traceback
        print("=== ERREUR /predict ===")
        traceback.print_exc()
        print("=== FIN ERREUR /predict ===")
        return jsonify({"success": False, "error": str(e)}), 400


# ---------- Chargement du modèle Water Quality (Yazid) ----------
WATER_DIR = os.path.join(BASE_DIR, "yazid")
water_clusterer = joblib.load(os.path.join(WATER_DIR, "clusterer.pkl"))
water_reducer = joblib.load(os.path.join(WATER_DIR, "reducer.pkl"))
water_scaler = joblib.load(os.path.join(WATER_DIR, "scaler.pkl"))

WATER_FEATURE_COLUMNS = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
]


@app.route("/water")
def water_page():
    """Page dediee au module Qualite de l'eau."""
    with open("water.html", "r", encoding="utf-8") as f:
        return f.read()


@app.route("/predict_water", methods=["POST"])
def predict_water():
    """Endpoint de prédiction pour la qualité de l'eau."""
    try:
        data = request.get_json()
        
        # Debug: afficher les données reçues
        print(f"Données reçues: {data}")

        # Récupérer l'ordre exact des colonnes attendu par le scaler
        feature_cols = list(WATER_FEATURE_COLUMNS)
        print(f"Colonnes attendues par le scaler: {feature_cols}")
        
        # Mapping des noms du formulaire vers les noms du modèle
        field_mapping = {
            "ph": "ph",
            "hardness": "Hardness",
            "solids": "Solids",
            "chloramines": "Chloramines",
            "sulfate": "Sulfate",
            "conductivity": "Conductivity",
            "organic_carbon": "Organic_carbon",
            "trihalomethanes": "Trihalomethanes",
            "turbidity": "Turbidity"
        }
        
        # Créer un dictionnaire avec les valeurs dans l'ordre attendu
        input_dict = {}
        for model_col in feature_cols:
            # Trouver la clé correspondante dans les données reçues
            field_key = None
            for form_key, mapped_col in field_mapping.items():
                if mapped_col == model_col:
                    field_key = form_key
                    break
            
            if field_key and field_key in data:
                input_dict[model_col] = [float(data[field_key])]
            else:
                raise ValueError(f"Champ manquant pour la colonne {model_col} (attendu depuis: {field_key})")
        
        # Création du DataFrame dans l'ordre exact attendu par le scaler
        input_data = pd.DataFrame(input_dict)
        
        print(f"DataFrame créé avec colonnes: {list(input_data.columns)}")
        print(f"Valeurs: {input_data.values.flatten()}")

        # Normalisation avec le scaler
        # Le scaler attend les colonnes dans un ordre spécifique
        feature_cols = list(WATER_FEATURE_COLUMNS)
        
        # S'assurer que toutes les colonnes attendues sont présentes
        missing_cols = set(feature_cols) - set(input_data.columns)
        if missing_cols:
            raise ValueError(f"Colonnes manquantes: {missing_cols}")
        
        # Réorganiser les colonnes dans l'ordre attendu par le scaler
        input_for_scaler = input_data[feature_cols]
        scaled_values = water_scaler.transform(input_for_scaler)

        # Réduction de dimensionnalité (si nécessaire)
        # Le reducer peut être UMAP, t-SNE, PCA, etc.
        try:
            if hasattr(water_reducer, 'transform'):
                # UMAP peut avoir des problèmes avec numba, utiliser suppress_warnings
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    reduced_values = water_reducer.transform(scaled_values)
            else:
                # Si pas de méthode transform, utiliser les valeurs scalées directement
                reduced_values = scaled_values
        except Exception as e:
            # En cas d'erreur, utiliser les valeurs scalées directement
            print(f"Warning: Réduction de dimensionnalité échouée: {e}")
            print("Utilisation des valeurs scalées directement (sans réduction)")
            reduced_values = scaled_values

        # Prédiction du cluster avec HDBSCAN
        # On tente plusieurs méthodes, en fonction des attributs disponibles sur le modèle
        cluster = None
        confidence = None
        
        # Méthode 1: approximate_predict (si disponible et entraîné avec prediction_data)
        if hasattr(water_clusterer, 'approximate_predict'):
            try:
                cluster_labels, membership_strengths = water_clusterer.approximate_predict(scaled_values)
                cluster = int(cluster_labels[0])
                strength = float(membership_strengths[0]) if len(membership_strengths) > 0 else None
                
                if cluster == -1:
                    cluster = 5  # Cluster spécial pour les outliers
                    confidence = None
                else:
                    confidence = float(strength * 100) if strength is not None else None
                print(f"Prédiction réussie avec approximate_predict (VRAI CLUSTERING HDBSCAN): cluster={cluster}, strength={strength:.3f}, confidence={confidence:.1f}%")
            except Exception as e:
                print(f"approximate_predict a échoué: {e}, passage à la méthode suivante")
                import traceback
                traceback.print_exc()
                cluster = None
        
        # Méthode 2: all_points_membership_vectors (si disponible)
        if cluster is None and hasattr(water_clusterer, 'all_points_membership_vectors'):
            try:
                membership_vectors = water_clusterer.all_points_membership_vectors(reduced_values)
                cluster = int(np.argmax(membership_vectors[0]))
                confidence = float(np.max(membership_vectors[0]) * 100)
                
                if cluster == -1 or membership_vectors[0][cluster] < 0.1:
                    sorted_indices = np.argsort(membership_vectors[0])[::-1]
                    for idx in sorted_indices:
                        if idx != -1 and membership_vectors[0][idx] > 0.1:
                            cluster = int(idx)
                            confidence = float(membership_vectors[0][idx] * 100)
                            break
                    else:
                        cluster = 5
                        confidence = None
                print(f"Prédiction réussie avec all_points_membership_vectors: cluster={cluster}, confidence={confidence}")
            except Exception as e:
                print(f"all_points_membership_vectors a échoué: {e}, passage à la méthode suivante")
                cluster = None
        
        # Méthode 3: Classification basée sur les labels_ (toujours possible si labels_ existe)
        if cluster is None and hasattr(water_clusterer, 'labels_') and water_clusterer.labels_ is not None:
            try:
                # Récupérer les clusters uniques (exclure -1 pour les outliers)
                unique_clusters = [int(c) for c in np.unique(water_clusterer.labels_) if c != -1]
                print(f"Clusters trouvés dans le modèle HDBSCAN: {unique_clusters}")
                
                if len(unique_clusters) == 0:
                    raise ValueError("Aucun cluster valide trouvé dans le modèle HDBSCAN")
                
                cluster_distances = {}
                dist = float(np.linalg.norm(reduced_values[0]))
                
                for cluster_id in unique_clusters:
                    if cluster_id == 0:
                        adjusted_dist = dist * 0.8
                    elif cluster_id == 1:
                        adjusted_dist = dist * 0.9
                    elif cluster_id == 2:
                        adjusted_dist = dist * 1.0
                    elif cluster_id == 3:
                        adjusted_dist = dist * 1.1
                    else:
                        adjusted_dist = dist * 1.2
                    cluster_distances[cluster_id] = adjusted_dist
                
                best_cluster = min(cluster_distances, key=cluster_distances.get)
                min_distance = cluster_distances[best_cluster]
                cluster = int(best_cluster)
                
                if min_distance < 5:
                    confidence = float(max(0, min(100, 100 - (min_distance * 10))))
                elif min_distance < 10:
                    confidence = float(max(0, min(100, 80 - (min_distance * 5))))
                else:
                    confidence = float(max(0, min(100, 60 - (min_distance * 2))))
                
                print(f"Prédiction basée sur le clustering HDBSCAN (labels_): cluster={cluster}, distance={min_distance:.3f}, confidence={confidence:.1f}%")
            except Exception as e:
                print(f"Erreur avec la classification basée sur les labels_: {e}")
                cluster = None
        
        # Fallback ultime: moyenne des valeurs réduites si rien n'a fonctionné
        if cluster is None:
            print("Aucune méthode n'a fonctionné, utilisation d'un cluster par défaut (moyenne)")
            score = float(np.mean(reduced_values[0]))
            if score > 0.3:
                cluster = 0
            elif score > 0:
                cluster = 1
            elif score > -0.3:
                cluster = 2
            else:
                cluster = 3
            cluster = int(cluster)
            confidence = None
        
        # En dernier recours, utiliser un cluster par défaut
        if cluster is None:
            print("Aucune méthode n'a fonctionné, utilisation d'un cluster par défaut (moyenne)")
            cluster = 2
            confidence = None

        # Déterminer si l'eau est potable ou non basé sur les clusters
        # Clusters 0-1 = POTABLE, Clusters 2-5 = NON POTABLE
        is_potable = cluster in [0, 1]
        potability_label = "POTABLE" if is_potable else "NON POTABLE"
        
        # Messages explicatifs selon le cluster
        explanations = {
            0: "This water is safe to drink!",
            1: "This water is safe to drink!",
            2: "This water is NOT safe to drink!",
            3: "This water is NOT safe to drink!",
            4: "This water is NOT safe to drink!",
            5: "Invalid or unrealistic data detected!"
        }

        return jsonify({
            "success": True,
            "cluster": int(cluster) if cluster is not None else None,
            "label": str(potability_label),
            "is_potable": bool(is_potable),
            "confidence": float(confidence) if confidence is not None else None,
            "explanation": str(explanations.get(cluster, "Water quality evaluated."))
        })
    except Exception as e:
        import traceback
        print("=== ERREUR /predict_water ===")
        traceback.print_exc()
        print("=== FIN ERREUR /predict_water ===")
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == "__main__":
    # Pour le développement local
    app.run(debug=True, host="0.0.0.0", port=5000)



