import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import streamlit as st
import matplotlib.pyplot as plt

# ------------------------------
# Step 1: Define universe
# ------------------------------
U = np.arange(0, 11, 1)

# ------------------------------
# Step 2: Define input variables
# ------------------------------
leaf_color = ctrl.Antecedent(U, 'leaf_color')
spot_severity = ctrl.Antecedent(U, 'spot_severity')
powder_presence = ctrl.Antecedent(U, 'powder_presence')
leaf_texture = ctrl.Antecedent(U, 'leaf_texture')
insect_presence = ctrl.Antecedent(U, 'insect_presence')

# ------------------------------
# Step 3: Define output variable
# ------------------------------
disease = ctrl.Consequent(U, 'disease')

# ------------------------------
# Step 4: Membership functions
# ------------------------------

# Leaf Color
leaf_color['green'] = fuzz.trimf(leaf_color.universe, [0, 0, 4])
leaf_color['light_yellow'] = fuzz.trimf(leaf_color.universe, [3, 5, 7])
leaf_color['dark_yellow'] = fuzz.trimf(leaf_color.universe, [6, 10, 10])

# Spot Severity
spot_severity['low'] = fuzz.trimf(spot_severity.universe, [0, 0, 3])
spot_severity['medium'] = fuzz.trimf(spot_severity.universe, [2, 5, 7])
spot_severity['high'] = fuzz.trimf(spot_severity.universe, [6, 10, 10])

# Powder Presence
powder_presence['none'] = fuzz.trimf(powder_presence.universe, [0, 0, 2])
powder_presence['mild'] = fuzz.trimf(powder_presence.universe, [1, 4, 6])
powder_presence['dense'] = fuzz.trimf(powder_presence.universe, [5, 10, 10])

# Leaf Texture
leaf_texture['smooth'] = fuzz.trimf(leaf_texture.universe, [0, 0, 3])
leaf_texture['slightly_rough'] = fuzz.trimf(leaf_texture.universe, [2, 5, 7])
leaf_texture['very_rough'] = fuzz.trimf(leaf_texture.universe, [6, 10, 10])

# Insect Presence
insect_presence['none'] = fuzz.trimf(insect_presence.universe, [0, 0, 2])
insect_presence['some'] = fuzz.trimf(insect_presence.universe, [1, 4, 6])
insect_presence['many'] = fuzz.trimf(insect_presence.universe, [5, 10, 10])

# Output Membership Functions
disease['healthy'] = fuzz.trimf(disease.universe, [0, 0, 2])
disease['nutrient_deficiency'] = fuzz.trimf(disease.universe, [2, 4, 6])
disease['fungal'] = fuzz.trimf(disease.universe, [4, 6, 8])
disease['bacterial'] = fuzz.trimf(disease.universe, [6, 8, 10])
disease['insect_damage'] = fuzz.trimf(disease.universe, [7, 9, 10])

# ------------------------------
# Step 5: Fuzzy rules (your exact 30)
# ------------------------------
rules = []

rules.append(ctrl.Rule(leaf_color['dark_yellow'] & spot_severity['high'], disease['nutrient_deficiency']))
rules.append(ctrl.Rule(leaf_color['light_yellow'] & spot_severity['low'], disease['nutrient_deficiency']))
rules.append(ctrl.Rule(powder_presence['dense'], disease['fungal']))
rules.append(ctrl.Rule(leaf_texture['very_rough'] & spot_severity['medium'], disease['fungal']))
rules.append(ctrl.Rule(insect_presence['many'], disease['insect_damage']))
rules.append(ctrl.Rule(leaf_color['green'] & spot_severity['low'], disease['healthy']))
rules.append(ctrl.Rule(powder_presence['mild'] & spot_severity['medium'], disease['fungal']))
rules.append(ctrl.Rule(leaf_texture['slightly_rough'] & insect_presence['some'], disease['insect_damage']))
rules.append(ctrl.Rule(leaf_color['dark_yellow'] & insect_presence['none'], disease['nutrient_deficiency']))
rules.append(ctrl.Rule(powder_presence['none'] & spot_severity['high'], disease['bacterial']))
rules.append(ctrl.Rule(leaf_texture['very_rough'] & insect_presence['some'], disease['insect_damage']))
rules.append(ctrl.Rule(leaf_color['light_yellow'] & powder_presence['none'], disease['nutrient_deficiency']))
rules.append(ctrl.Rule(leaf_color['dark_yellow'] & spot_severity['medium'], disease['nutrient_deficiency']))
rules.append(ctrl.Rule(powder_presence['dense'] & leaf_texture['very_rough'], disease['fungal']))
rules.append(ctrl.Rule(insect_presence['some'] & spot_severity['medium'], disease['insect_damage']))
rules.append(ctrl.Rule(leaf_color['green'] & powder_presence['none'], disease['healthy']))
rules.append(ctrl.Rule(spot_severity['low'] & insect_presence['none'], disease['healthy']))
rules.append(ctrl.Rule(leaf_color['light_yellow'] & spot_severity['high'], disease['nutrient_deficiency']))
rules.append(ctrl.Rule(powder_presence['mild'] & leaf_texture['slightly_rough'], disease['fungal']))
rules.append(ctrl.Rule(leaf_color['dark_yellow'] & insect_presence['many'], disease['insect_damage']))
rules.append(ctrl.Rule(spot_severity['medium'] & powder_presence['dense'], disease['fungal']))
rules.append(ctrl.Rule(leaf_texture['smooth'] & insect_presence['many'], disease['insect_damage']))
rules.append(ctrl.Rule(leaf_color['light_yellow'] & powder_presence['dense'], disease['fungal']))
rules.append(ctrl.Rule(leaf_texture['slightly_rough'] & spot_severity['high'], disease['fungal']))
rules.append(ctrl.Rule(powder_presence['none'] & leaf_texture['smooth'], disease['healthy']))
rules.append(ctrl.Rule(leaf_color['dark_yellow'] & powder_presence['mild'], disease['fungal']))
rules.append(ctrl.Rule(spot_severity['high'] & insect_presence['many'], disease['insect_damage']))
rules.append(ctrl.Rule(leaf_color['green'] & insect_presence['some'], disease['insect_damage']))
rules.append(ctrl.Rule(leaf_texture['very_rough'] & spot_severity['low'], disease['bacterial']))
rules.append(ctrl.Rule(powder_presence['dense'] & insect_presence['none'], disease['fungal']))

# ------------------------------
# Step 6: Control System
# ------------------------------
disease_ctrl = ctrl.ControlSystem(rules)

def diagnose(lc, ss, pp, lt, ip):
    sim = ctrl.ControlSystemSimulation(disease_ctrl)

    sim.input['leaf_color'] = lc
    sim.input['spot_severity'] = ss
    sim.input['powder_presence'] = pp
    sim.input['leaf_texture'] = lt
    sim.input['insect_presence'] = ip

    sim.compute()
    score = float(sim.output['disease'])

    # choose label by max membership at score
    memberships = {
        'Healthy': fuzz.interp_membership(U, disease['healthy'].mf, score),
        'Nutrient Deficiency': fuzz.interp_membership(U, disease['nutrient_deficiency'].mf, score),
        'Fungal Disease': fuzz.interp_membership(U, disease['fungal'].mf, score),
        'Bacterial Disease': fuzz.interp_membership(U, disease['bacterial'].mf, score),
        'Insect Damage': fuzz.interp_membership(U, disease['insect_damage'].mf, score),
    }
    label = max(memberships, key=memberships.get)

    return score, label, sim

# ------------------------------
# Step 7: Streamlit GUI
# ------------------------------
st.set_page_config(page_title="Fuzzy Leaf Disease Diagnosis", layout="centered")
st.title("🍃 Fuzzy Logic Leaf Disease Diagnosis")
st.write("Move sliders (0–10), then click **Diagnose**.")

lc = st.slider("Leaf Color (0=Green, 10=Dark Yellow)", 0.0, 10.0, 2.0, 0.5)
ss = st.slider("Spot Severity (0=Low, 10=High)", 0.0, 10.0, 3.0, 0.5)
pp = st.slider("Powder Presence (0=None, 10=Dense)", 0.0, 10.0, 4.0, 0.5)
lt = st.slider("Leaf Texture (0=Smooth, 10=Very Rough)", 0.0, 10.0, 1.0, 0.5)
ip = st.slider("Insect Presence (0=None, 10=Many)", 0.0, 10.0, 1.0, 0.5)

if st.button("Diagnose"):
    score, label, sim = diagnose(lc, ss, pp, lt, ip)

    st.subheader("Result")
    st.metric("Predicted Disease Severity (0–10)", f"{score:.2f}")
    st.success(f"**Final Diagnosis:** {label}")

    with st.expander("Show Output Membership Plot"):
        fig, ax = plt.subplots()
        for name in disease.terms:
            ax.plot(U, disease[name].mf, label=name)
        ax.axvline(score, linestyle="--")
        ax.set_title("Disease Output Membership Functions")
        ax.set_xlabel("Disease Severity")
        ax.set_ylabel("Membership")
        ax.legend()
        st.pyplot(fig)
