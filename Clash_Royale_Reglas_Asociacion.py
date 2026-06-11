# %% [markdown]
# # Minería de Datos — Reglas de Asociación en Clash Royale
# ### Análisis de Co-ocurrencia de Cartas en Mazos Ganadores (Season 18)
# 
# **Asignatura:** Minería de Datos  
# **Dataset:** Clash Royale S18 Ladder — 2.8M partidas (Kaggle)  
# **Algoritmo:** Apriori (mlxtend)  
# **Métricas:** Soporte · Confianza · Lift
# 
# ---
# > **Objetivo:** Descubrir qué combinaciones de cartas aparecen juntas con mayor frecuencia  
# > en los mazos de los jugadores ganadores, y cuantificar la fuerza de esas asociaciones.
# 

# %% [markdown]
# ## Importaciones y configuración


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import networkx as nx
import warnings
warnings.filterwarnings("ignore")

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# ── Estilo de gráficas ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})
PALETTE = ["#E84A5F", "#FF847C", "#FECEA8", "#99B898", "#2A363B"]
sns.set_palette(PALETTE)

RUTA_CSV = "battlesStaging_12272020_WL_tagged.csv"

MUESTRA        = 500_000   # Filas a leer (reduce si tu PC es lenta)
MIN_SUPPORT    = 0.02      # 2% mínimo de los mazos
MIN_CONFIDENCE = 0.50      # 50% de confianza mínima
MIN_LIFT       = 1.5       # Solo asociaciones positivas

print("Configuración lista")
print(f"   Archivo: {RUTA_CSV}")
print(f"   Muestra máxima: {MUESTRA:,} filas")


# %% [markdown]
# ## Diccionario de IDs → Nombres de cartas

df = pd.read_csv("CardMasterListSeason18_12082020.csv")

CARD_NAMES = {
    row["team.card1.id"]: row["team.card1.name"]
    for _, row in df.iterrows()
}

def id_to_name(card_id):
    try: return CARD_NAMES.get(int(card_id), f"Card_{int(card_id)}")
    except: return str(card_id)

# %% [markdown]
# ## Carga del dataset

print(f"Cargando {MUESTRA:,} filas del dataset...")
df_raw = pd.read_csv(RUTA_CSV, nrows=MUESTRA, low_memory=False)

print(f"✅ Dataset cargado")
print(f"   Filas:   {len(df_raw):,}")
print(f"   Columnas: {len(df_raw.columns)}")
print()
df_raw.head(3)


# %% [markdown]
## Preparación del dataset transaccional

WINNER_COLS = [f"winner.card{i}.id" for i in range(1, 9)]

decks_df = df_raw[WINNER_COLS].copy().dropna()
print(f"Mazos válidos: {len(decks_df):,}")

# Convertir IDs a nombres
for col in WINNER_COLS:
    decks_df[col] = decks_df[col].apply(id_to_name)

# Lista de transacciones
transactions = decks_df.values.tolist()

print("\nEjemplo de mazo ganador (como transacción):")
print(transactions[0])



# %% [markdown]
# ## One-Hot Encoding + Algoritmo Apriori
# > Esta celda puede tardar 1–2 minutos.


print("Aplicando TransactionEncoder...")
te = TransactionEncoder()
te_array = te.fit(transactions).transform(transactions)
df_encoded = pd.DataFrame(te_array, columns=te.columns_)

print(f"Dataset codificado: {df_encoded.shape[0]:,} mazos × {df_encoded.shape[1]} cartas únicas")
print()

print(f"Ejecutando Apriori (min_support={MIN_SUPPORT})...")
frequent_itemsets = apriori(
    df_encoded,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=4
)
frequent_itemsets["length"] = frequent_itemsets["itemsets"].apply(len)
print(f"✅ Itemsets frecuentes encontrados: {len(frequent_itemsets):,}")
for s in [1,2,3,4]:
    n = len(frequent_itemsets[frequent_itemsets["length"]==s])
    print(f"   Tamaño {s}: {n:,} itemsets")

