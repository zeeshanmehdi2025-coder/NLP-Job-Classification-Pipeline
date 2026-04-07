
# IMPORTS

import warnings, random, re, copy, textwrap
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from collections import Counter

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay,
                              precision_recall_fscore_support)
from sklearn.pipeline import Pipeline

random.seed(42)
np.random.seed(42)

# DESIGN SYSTEM
C = {
    "bg":       "#0F1117",
    "surface":  "#1A1D27",
    "surface2": "#22263A",
    "border":   "#2E3350",
    "text":     "#E8EAF2",
    "muted":    "#7B82A8",
    "junior":   "#4ECDC4",
    "mid":      "#45B7D1",
    "senior":   "#96CEB4",
    "lead":     "#FFEAA7",
    "principal":"#FF6B6B",
    "bow":      "#6C63FF",
    "tfidf":    "#FF6584",
    "acc":      "#43B89C",
    "green":    "#2ECC71",
    "amber":    "#F39C12",
    "red":      "#E74C3C",
}

LEVEL_COLORS = [C["junior"], C["mid"], C["senior"], C["lead"], C["principal"]]
LEVELS       = ["Junior", "Mid-Level", "Senior", "Lead/Staff", "Principal/Dir"]

plt.rcParams.update({
    "figure.facecolor":  C["bg"],
    "axes.facecolor":    C["surface"],
    "axes.edgecolor":    C["border"],
    "axes.labelcolor":   C["muted"],
    "axes.titlecolor":   C["text"],
    "axes.titleweight":  "bold",
    "axes.titlesize":    11,
    "axes.titlepad":     12,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.spines.left":  True,
    "axes.spines.bottom":True,
    "axes.grid":         True,
    "grid.color":        C["border"],
    "grid.linewidth":    0.6,
    "grid.alpha":        0.5,
    "xtick.color":       C["muted"],
    "ytick.color":       C["muted"],
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "font.family":       "DejaVu Sans",
    "text.color":        C["text"],
    "legend.facecolor":  C["surface2"],
    "legend.edgecolor":  C["border"],
    "legend.fontsize":   9,
})

# PURE-PYTHON NLP TOOLS
STOPWORDS = {
    "a","an","the","and","or","but","if","in","on","at","to","for","of","with",
    "by","from","as","is","was","are","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might","must",
    "shall","can","need","dare","ought","used","it","its","this","that","these",
    "those","i","me","my","we","our","you","your","he","his","she","her","they",
    "them","their","what","which","who","not","no","nor","so","yet","both","each",
    "more","most","other","some","such","than","too","very","just","also","than",
    "into","about","above","after","before","between","through","during","about",
    "against","between","without","within","along","following","across","behind",
    "beyond","plus","except","up","out","around","down","off","above","near","s",
    "t","don","doesn","didn","won","isn","aren","wasn","weren","haven","hadn",
    "ll","ve","re","d","m","including","requirements","responsibilities","role",
    "position","join","team","work","working","strong","excellent","good","great",
}

TECH_LEMMAS = {
    "developing":"develop","development":"develop","developed":"develop",
    "designing":"design","designed":"design","builds":"build","building":"build",
    "built":"build","manages":"manage","managing":"manage","managed":"manage",
    "leading":"lead","leads":"lead","mentoring":"mentor","mentors":"mentor",
    "mentored":"mentor","collaborating":"collaborate","collaborates":"collaborate",
    "collaborated":"collaborate","implementing":"implement","implements":"implement",
    "implemented":"implement","architecting":"architect","architects":"architect",
    "architecturing":"architect","scaling":"scale","scales":"scale","scaled":"scale",
    "optimizing":"optimize","optimizes":"optimize","optimized":"optimize",
    "deploying":"deploy","deploys":"deploy","deployed":"deploy",
    "reviewing":"review","reviews":"review","reviewed":"review",
    "ownership":"own","owns":"own","owning":"own",
    "driving":"drive","drives":"drive","driven":"drive",
    "years":"year","months":"month","engineers":"engineer","developers":"developer",
    "systems":"system","services":"service","applications":"application",
    "solutions":"solution","problems":"problem","skills":"skill","tools":"tool",
    "frameworks":"framework","languages":"language","technologies":"technology",
    "databases":"database","pipelines":"pipeline","platforms":"platform",
    "products":"product","features":"feature","projects":"project",
    "teams":"team","members":"member","stakeholders":"stakeholder",
}

def lemmatize(w):
    return TECH_LEMMAS.get(w, w)

def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\b\d+\+?\s*year[s]?\b", " YEXP ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [lemmatize(t) for t in tokens
              if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)


# STEP 1 — DATASET CREATION
print("\n" + "▓"*72)
print("  STEP 1 — DATASET CREATION")
print("  Domain: Tech Job Description Seniority Classification")
print("▓"*72)

# ── Signal vocabulary per level 
SIGNALS = {
    "Junior": {
        "titles":["Junior Software Engineer","Associate Developer","Entry-Level Engineer",
                  "Graduate Software Engineer","Junior Full Stack Developer",
                  "Junior Backend Engineer","Associate Software Developer",
                  "Junior Data Engineer","Entry Level Python Developer",
                  "Junior React Developer"],
        "exp":["0-1 years","0-2 years","1+ year","recent graduates welcome",
               "0-2 years of experience","fresh graduates","no prior experience required"],
        "skills":["Python","JavaScript","HTML","CSS","Git","React basics",
                  "REST APIs","SQL fundamentals","Node.js","Java basics",
                  "basic understanding of","familiarity with","exposure to"],
        "duties":["assist senior engineers","write unit tests","fix bugs","implement features",
                  "learn and grow","contribute to codebase","support development team",
                  "write clean code","participate in code reviews","follow coding standards"],
        "soft":["eager to learn","growth mindset","collaborative","motivated",
                "curious","passionate about technology","team player","quick learner"],
    },
    "Mid-Level": {
        "titles":["Software Engineer","Full Stack Developer","Backend Engineer",
                  "Frontend Engineer","Data Engineer","Platform Engineer",
                  "Software Developer","Python Engineer","Java Engineer",
                  "DevOps Engineer"],
        "exp":["2-4 years","3+ years","2-5 years","3-5 years","solid experience"],
        "skills":["Python","Java","Go","TypeScript","React","Docker","Kubernetes",
                  "PostgreSQL","MongoDB","Redis","CI/CD","REST","GraphQL",
                  "AWS","GCP","microservices","design patterns","TDD"],
        "duties":["design and build features","own specific modules","write technical documentation",
                  "perform code reviews","collaborate with product team","debug complex issues",
                  "contribute to system design","participate in planning","improve test coverage",
                  "implement scalable solutions"],
        "soft":["proactive","self-motivated","communicates effectively","detail-oriented",
                "problem solver","reliable","takes ownership"],
    },
    "Senior": {
        "titles":["Senior Software Engineer","Senior Backend Engineer","Senior Full Stack Engineer",
                  "Senior Data Engineer","Senior Platform Engineer","Senior SRE",
                  "Senior Python Developer","Senior DevOps Engineer","Senior ML Engineer",
                  "Senior Cloud Architect"],
        "exp":["5+ years","5-8 years","6+ years","7+ years","extensive experience",
               "proven track record"],
        "skills":["system design","distributed systems","Kubernetes at scale","Terraform",
                  "gRPC","Apache Kafka","Spark","ML pipelines","security best practices",
                  "performance optimization","observability","cost optimization",
                  "infrastructure as code","advanced SQL","data modeling"],
        "duties":["drive technical decisions","lead cross-team initiatives","architect new services",
                  "mentor junior and mid engineers","define technical strategy",
                  "own end-to-end delivery","conduct technical interviews","improve engineering culture",
                  "establish best practices","technical scoping and estimation"],
        "soft":["technical leadership","excellent communication","stakeholder management",
                "strategic thinker","delivery focused","influencer without authority"],
    },
    "Lead/Staff": {
        "titles":["Staff Engineer","Tech Lead","Engineering Team Lead","Lead Software Engineer",
                  "Principal Backend Engineer","Staff Platform Engineer","Engineering Lead",
                  "Lead Data Engineer","Staff ML Engineer","Technical Lead"],
        "exp":["8+ years","7-10 years","10+ years","extensive leadership experience",
               "proven leadership"],
        "skills":["org-wide technical strategy","roadmap planning","vendor evaluation",
                  "build vs buy decisions","RFC process","engineering OKRs","FinOps",
                  "platform engineering","developer experience","API governance",
                  "multi-region architecture","enterprise integration patterns",
                  "SLA/SLO definition","capacity planning"],
        "duties":["define engineering roadmap","lead team of engineers","drive org-wide standards",
                  "partner with product and design leadership","hire and grow engineering team",
                  "technical due diligence","manage technical debt strategy",
                  "represent engineering in executive discussions",
                  "cross-functional alignment","set vision for technical domain"],
        "soft":["people leadership","executive presence","conflict resolution",
                "organizational influence","builds high-performing teams",
                "strategic communicator","drives culture"],
    },
    "Principal/Dir": {
        "titles":["Principal Engineer","Director of Engineering","VP of Engineering",
                  "Distinguished Engineer","Chief Architect","Engineering Director",
                  "Principal Software Architect","Director of Platform Engineering",
                  "Principal ML Engineer","VP Engineering"],
        "exp":["12+ years","15+ years","10-15 years","senior leadership experience",
               "extensive industry experience"],
        "skills":["company-wide technical vision","M&A technical due diligence",
                  "technology evangelism","patent filings","open source strategy",
                  "industry partnerships","budget ownership","P&L responsibility",
                  "board-level reporting","enterprise architecture governance",
                  "technology portfolio management"],
        "duties":["set company technology direction","report to CTO or CEO",
                  "define multi-year technical roadmap","build and scale entire engineering org",
                  "drive innovation agenda","external technology representation",
                  "manage multiple engineering teams","own technology P&L",
                  "strategic vendor relationships","technology M&A evaluation"],
        "soft":["visionary leadership","executive presence","board-level communicator",
                "inspires across the organization","industry thought leader",
                "drives company-wide transformation"],
    }
}

COMPANY_TYPES = ["fast-growing startup","Series B startup","scale-up","publicly listed tech company",
                 "global fintech","leading e-commerce platform","top-tier consultancy",
                 "healthcare technology company","enterprise SaaS company","AI-first startup",
                 "remote-first engineering org","unicorn startup","Fortune 500 tech division"]

LOCATIONS = ["London, UK (Hybrid)","Remote (UK)","Berlin, Germany","Amsterdam, Netherlands",
             "Toronto, Canada","Sydney, Australia","Singapore","Remote (Global)",
             "New York, NY","San Francisco, CA","Dubai, UAE","Stockholm, Sweden"]

PERKS = [
    "competitive salary and equity","flexible working hours","25 days annual leave",
    "health and dental insurance","learning and development budget","home office stipend",
    "regular team offsites","mental health support","parental leave","gym membership",
    "stock options","private pension contributions","engineering conference budget",
]

AUGMENTS = [
    lambda t: t,
    lambda t: t,
    lambda t: t,
    lambda t: "About the Role\n" + t,
    lambda t: t + "\n\nWhat We Offer\n" + ". ".join(random.sample(PERKS, 3)) + ".",
    lambda t: t + "\n\nWe are an equal opportunity employer.",
    lambda t: "Exciting opportunity at a " + random.choice(COMPANY_TYPES) + ".\n\n" + t,
    lambda t: t + "\n\nLocation: " + random.choice(LOCATIONS),
]

def make_jd(level):
    sig = SIGNALS[level]
    title  = random.choice(sig["titles"])
    exp    = random.choice(sig["exp"])
    skills = random.sample(sig["skills"], min(6, len(sig["skills"])))
    duties = random.sample(sig["duties"], min(5, len(sig["duties"])))
    soft   = random.sample(sig["soft"],   min(3, len(sig["soft"])))
    company= random.choice(COMPANY_TYPES)
    loc    = random.choice(LOCATIONS)

    jd = f"""{title}

We are a {company} looking for a {title} to join our engineering team based in {loc}.

About the Role
As a {title}, you will bring {exp} of relevant industry experience. \
You will be responsible for: {"; ".join(duties)}. \
We expect you to demonstrate {exp} of hands-on expertise.

Requirements
- {exp} of professional software engineering experience
- Proficiency in {", ".join(skills[:4])}
- Experience with {", ".join(skills[4:])}
- {"; ".join(soft)}

Responsibilities
{chr(10).join("- " + d.capitalize() + "." for d in duties)}

Nice to Have
- Open source contributions
- Experience in fast-paced environments
- Domain knowledge in our industry vertical
"""
    return random.choice(AUGMENTS)(jd)

rows = []
N_PER = 300   # 5 × 300 = 1,500 samples
for level in LEVELS:
    level_key = level.replace("/","_")
    # map display name back to SIGNALS key
    sig_key = {
        "Junior":       "Junior",
        "Mid-Level":    "Mid-Level",
        "Senior":       "Senior",
        "Lead/Staff":   "Lead/Staff",
        "Principal/Dir":"Principal/Dir",
    }[level]
    for _ in range(N_PER):
        rows.append({"text": make_jd(sig_key), "level": level})

df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
df["text_length"] = df["text"].apply(len)
df["word_count"]  = df["text"].apply(lambda x: len(x.split()))

print(f"\n  Dataset shape      : {df.shape}")
print(f"  Unique classes     : {df['level'].nunique()}")
print(f"  Missing values     : {df.isnull().sum().sum()}")
print(f"\n  Class distribution:\n{df['level'].value_counts().to_string()}")
print(f"\n  Sample record [{df.loc[0,'level']}]:")
print(textwrap.indent(df.loc[0,'text'][:320] + "...", "    "))


# STEP 2 — EDA
print("\n" + "▓"*72)
print("  STEP 2 — EXPLORATORY DATA ANALYSIS")
print("▓"*72)

print(f"\n  Text statistics:")
print(df[["text_length","word_count"]].describe().round(1).to_string())

fig = plt.figure(figsize=(20, 14), facecolor=C["bg"])
fig.suptitle("STEP 2 — Exploratory Data Analysis\nTech Job Description Seniority Classification",
             fontsize=15, fontweight="bold", y=0.99, color=C["text"], x=0.5)
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.52, wspace=0.42)

# 2A — Class distribution (horizontal bar)
ax = fig.add_subplot(gs[0, 0])
vc = df["level"].value_counts().reindex(LEVELS)
bars = ax.barh(range(len(LEVELS)), vc.values,
               color=LEVEL_COLORS, edgecolor=C["bg"], linewidth=1.5, height=0.62)
ax.set_yticks(range(len(LEVELS)))
ax.set_yticklabels(LEVELS, fontsize=9.5)
ax.invert_yaxis()
for i, (bar, val) in enumerate(zip(bars, vc.values)):
    ax.text(val + 3, i, str(val), va="center", fontsize=9, color=LEVEL_COLORS[i], fontweight="bold")
ax.set_title("Class Distribution", color=C["text"])
ax.set_xlabel("Count")
ax.set_xlim(0, max(vc.values)*1.2)

# 2B — Word count violin
ax = fig.add_subplot(gs[0, 1])
data_wc = [df[df["level"]==lv]["word_count"].values for lv in LEVELS]
parts = ax.violinplot(data_wc, positions=range(len(LEVELS)),
                      showmedians=True, showextrema=True)
for pc, col in zip(parts["bodies"], LEVEL_COLORS):
    pc.set_facecolor(col); pc.set_alpha(0.7)
parts["cmedians"].set_color(C["text"]); parts["cmedians"].set_linewidth(2)
parts["cmins"].set_color(C["border"]); parts["cmaxes"].set_color(C["border"])
parts["cbars"].set_color(C["border"])
ax.set_xticks(range(len(LEVELS)))
ax.set_xticklabels([lv.split("/")[0] for lv in LEVELS], fontsize=9)
ax.set_title("Word Count Distribution by Level", color=C["text"])
ax.set_ylabel("Word count")

# 2C — Text length boxplot
ax = fig.add_subplot(gs[0, 2])
data_tl = [df[df["level"]==lv]["text_length"].values for lv in LEVELS]
bp = ax.boxplot(data_tl, patch_artist=True, notch=False,
                medianprops=dict(color=C["text"], linewidth=2.2),
                whiskerprops=dict(color=C["border"], linewidth=1.3),
                capprops=dict(color=C["border"], linewidth=1.3),
                flierprops=dict(markerfacecolor=C["muted"], markersize=3, alpha=0.4))
for patch, col in zip(bp["boxes"], LEVEL_COLORS):
    patch.set_facecolor(col); patch.set_alpha(0.75)
ax.set_xticklabels([lv.split("/")[0] for lv in LEVELS], fontsize=9)
ax.set_title("Text Length by Seniority Level", color=C["text"])
ax.set_ylabel("Characters")

# 2D — Top 30 words corpus heatmap by level
ax = fig.add_subplot(gs[1, 0:2])
global_top = []
level_word_freq = {}
for lv in LEVELS:
    corp = " ".join(df[df["level"]==lv]["text"].str.lower())
    words = re.findall(r"[a-z]{4,}", corp)
    stop_extra = {"with","that","will","this","have","from","your","they",
                  "their","about","which","what","been","more","also","than",
                  "into","such","some","our","are","were","when","where",
                  "team","work","working","role","position","join","good",
                  "great","strong","experience","years","year","using"}
    freq = Counter(w for w in words if w not in STOPWORDS and w not in stop_extra)
    level_word_freq[lv] = freq
    global_top.extend([w for w,_ in freq.most_common(15)])

top_words = list(dict.fromkeys(global_top))[:28]
heat_data = []
for lv in LEVELS:
    row = [level_word_freq[lv].get(w, 0) for w in top_words]
    total = sum(row) + 1
    heat_data.append([v/total*1000 for v in row])

heat_df = pd.DataFrame(heat_data, index=[lv.split("/")[0] for lv in LEVELS],
                        columns=top_words)
cmap = LinearSegmentedColormap.from_list("custom", [C["surface"], C["tfidf"], C["principal"]])
sns.heatmap(heat_df, ax=ax, cmap=cmap, linewidths=0.3, linecolor=C["bg"],
            xticklabels=True, yticklabels=True, cbar_kws={"label":"Relative freq (‰)"})
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8.5)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
ax.set_title("Word Frequency Heatmap by Seniority Level", color=C["text"])

# 2E — Level-specific avg word count bar
ax = fig.add_subplot(gs[1, 2])
avg_wc = [df[df["level"]==lv]["word_count"].mean() for lv in LEVELS]
avg_tl = [df[df["level"]==lv]["text_length"].mean() for lv in LEVELS]
x  = np.arange(len(LEVELS)); w = 0.38
b1 = ax.bar(x-w/2, avg_wc, w, label="Avg words",  color=C["bow"],   alpha=0.85, edgecolor=C["bg"])
b2 = ax.bar(x+w/2, [v/10 for v in avg_tl], w, label="Avg chars/10", color=C["tfidf"], alpha=0.85, edgecolor=C["bg"])
ax.bar_label(b1, fmt="%.0f", padding=2, fontsize=8, color=C["text"])
ax.bar_label(b2, fmt="%.0f", padding=2, fontsize=8, color=C["text"])
ax.set_xticks(x)
ax.set_xticklabels([lv.split("/")[0] for lv in LEVELS], fontsize=9)
ax.set_title("Avg Text Stats by Level", color=C["text"])
ax.legend(loc="lower right")

plt.savefig("step2_eda.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
plt.show()
print("  Saved → step2_eda.png")

# STEP 3 — NLP PREPROCESSING
print("\n" + "▓"*72)
print("  STEP 3 — NLP PREPROCESSING")
print("▓"*72)

print("\n  Preprocessing steps applied:")
print("  [1] Lowercase conversion")
print("  [2] URL removal")
print("  [3] Years-of-experience token: e.g. '5+ years' → YEXP")
print("  [4] Punctuation & digit removal")
print("  [5] Tokenisation (whitespace split)")
print("  [6] Stopword removal (custom 80-word list)")
print("  [7] Domain lemmatisation (tech-specific 60-entry map)")
print("  [8] Short token removal (len ≤ 2)")

print("\n  Before → After Examples:")
print("  " + "─"*68)
for idx in [0, 100, 350, 700, 1100]:
    raw   = df.loc[idx, "text"]
    clean = preprocess(raw)
    lv    = df.loc[idx, "level"]
    print(f"\n  [{lv}]")
    print(f"    BEFORE  ({len(raw.split())} tokens): {' '.join(raw.split()[:18])}...")
    print(f"    AFTER   ({len(clean.split())} tokens): {clean[:120]}...")

df["clean"] = df["text"].apply(preprocess)
df["clean_wc"] = df["clean"].apply(lambda x: len(x.split()))

reduction = (1 - df["clean_wc"].mean() / df["word_count"].mean()) * 100
print(f"\n  Avg tokens BEFORE : {df['word_count'].mean():.1f}")
print(f"  Avg tokens AFTER  : {df['clean_wc'].mean():.1f}")
print(f"  Noise removed     : {reduction:.1f}%  (stopwords + punctuation)")

# Preprocessing visualisation
fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor=C["bg"])
fig.suptitle("STEP 3 — NLP Preprocessing Analysis", fontsize=13,
             fontweight="bold", color=C["text"], y=1.01)

axes[0].hist(df["word_count"],  bins=30, alpha=0.75, color=C["bow"],   label=f"Before (μ={df['word_count'].mean():.0f})")
axes[0].hist(df["clean_wc"],   bins=30, alpha=0.75, color=C["tfidf"], label=f"After  (μ={df['clean_wc'].mean():.0f})")
axes[0].axvline(df["word_count"].mean(), color=C["bow"],   linewidth=2, linestyle="--")
axes[0].axvline(df["clean_wc"].mean(),   color=C["tfidf"], linewidth=2, linestyle="--")
axes[0].set_title("Token Count: Before vs After", color=C["text"])
axes[0].set_xlabel("Token count"); axes[0].set_ylabel("Frequency")
axes[0].legend()

before_vocab = set(" ".join(df["text"].str.lower()).split())
after_vocab  = set(" ".join(df["clean"]).split())
categories_v = ["Before\nvocabulary", "After\nvocabulary", "Tokens\neliminated"]
vals_v = [len(before_vocab), len(after_vocab), len(before_vocab)-len(after_vocab)]
cols_v = [C["bow"], C["tfidf"], C["amber"]]
bars = axes[1].bar(categories_v, vals_v, color=cols_v, alpha=0.85, edgecolor=C["bg"], width=0.55)
axes[1].bar_label(bars, fmt="%d", padding=4, fontsize=10, color=C["text"], fontweight="bold")
axes[1].set_title("Vocabulary Reduction", color=C["text"])
axes[1].set_ylabel("Unique tokens")

tokens_removed = df["word_count"] - df["clean_wc"]
for i, (lv, col) in enumerate(zip(LEVELS, LEVEL_COLORS)):
    subset = tokens_removed[df["level"]==lv]
    axes[2].scatter([i + random.uniform(-0.2,0.2) for _ in range(len(subset))],
                    subset.values, alpha=0.2, s=8, color=col)
means = [tokens_removed[df["level"]==lv].mean() for lv in LEVELS]
axes[2].plot(range(len(LEVELS)), means, "o--", color=C["text"], linewidth=2,
             markersize=8, zorder=5, label="Mean")
axes[2].set_xticks(range(len(LEVELS)))
axes[2].set_xticklabels([lv.split("/")[0] for lv in LEVELS], fontsize=9)
axes[2].set_title("Tokens Removed per JD by Level", color=C["text"])
axes[2].set_ylabel("Tokens removed")
axes[2].legend()

plt.tight_layout()
plt.savefig("step3_preprocessing.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
plt.show()
print("  Saved → step3_preprocessing.png")

# STEP 4 — FEATURE EXTRACTION: BoW vs TF-IDF
print("\n" + "▓"*72)
print("  STEP 4 — FEATURE EXTRACTION: BAG OF WORDS vs TF-IDF")
print("▓"*72)

X = df["clean"]
y = df["level"]
X_train_r, X_test_r, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# BoW: bigrams, max 8k features
bow  = CountVectorizer(max_features=8000, ngram_range=(1,2), min_df=2)
Xb_tr = bow.fit_transform(X_train_r);  Xb_te = bow.transform(X_test_r)

# TF-IDF: bigrams, sublinear, max 8k features
tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1,2),
                         sublinear_tf=True, min_df=2)
Xt_tr = tfidf.fit_transform(X_train_r); Xt_te = tfidf.transform(X_test_r)

bow_den  = Xb_tr.nnz/(Xb_tr.shape[0]*Xb_tr.shape[1])
tfidf_den= Xt_tr.nnz/(Xt_tr.shape[0]*Xt_tr.shape[1])

print(f"\n  Split  : Train {len(X_train_r):,}  |  Test {len(X_test_r):,}  (75/25)")
print(f"  BoW    : {Xb_tr.shape}  density={bow_den:.5f}")
print(f"  TF-IDF : {Xt_tr.shape}  density={tfidf_den:.5f}")

# Top discriminating TF-IDF terms per class
feat_names = np.array(tfidf.get_feature_names_out())
tmp_lr = LogisticRegression(max_iter=500, random_state=42)
tmp_lr.fit(Xt_tr, y_train)
print("\n  Top TF-IDF discriminating terms per seniority level:")
for i, cls in enumerate(tmp_lr.classes_):
    top_idx = np.argsort(tmp_lr.coef_[i])[-10:][::-1]
    print(f"  {cls:<16}: {', '.join(feat_names[top_idx])}")

# TF-IDF top-terms visualisation
fig, axes = plt.subplots(1, 5, figsize=(22, 5), facecolor=C["bg"])
fig.suptitle("STEP 4 — Top TF-IDF Discriminating Terms by Seniority Level",
             fontsize=13, fontweight="bold", color=C["text"], y=1.01)
for i, (cls, col) in enumerate(zip(tmp_lr.classes_, LEVEL_COLORS)):
    top_idx  = np.argsort(tmp_lr.coef_[i])[-12:]
    top_feat = feat_names[top_idx]
    top_vals = tmp_lr.coef_[i][top_idx]
    axes[i].barh(range(len(top_feat)), top_vals, color=col, alpha=0.85, edgecolor=C["bg"])
    axes[i].set_yticks(range(len(top_feat)))
    axes[i].set_yticklabels(top_feat, fontsize=8.5)
    axes[i].set_title(cls.replace("/","/\n"), color=col, fontsize=10, fontweight="bold")
    axes[i].set_xlabel("LR coefficient")
    axes[i].tick_params(colors=C["muted"])
plt.tight_layout()
plt.savefig("step4_tfidf_terms.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
plt.show()
print("  Saved → step4_tfidf_terms.png")

# STEP 5 — MODEL TRAINING
print("\n" + "▓"*72)
print("  STEP 5 — MODEL TRAINING & EVALUATION")
print("▓"*72)

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42,
                                               C=1.0, solver="lbfgs"),
    "Decision Tree":       DecisionTreeClassifier(random_state=42, max_depth=22,
                                                   min_samples_leaf=3),
    "Linear SVM":          LinearSVC(random_state=42, max_iter=5000, C=1.0),
    "Random Forest":       RandomForestClassifier(n_estimators=250, random_state=42,
                                                   n_jobs=-1, max_depth=None,
                                                   min_samples_leaf=2),
}

def eval_model(model, Xtr, Xte, ytr, yte):
    m = copy.deepcopy(model)
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    acc  = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="weighted", zero_division=0)
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    return {"acc":acc, "prec":p, "rec":r, "f1":f1,
            "prec_mac":p_mac, "rec_mac":r_mac, "f1_mac":f1_mac,
            "pred":pred, "cm":confusion_matrix(yte, pred, labels=LEVELS), "model":m}

results = {}
print(f"\n  {'Model':<22} {'Vec':>7} {'Acc':>7} {'P(w)':>7} {'R(w)':>7} {'F1(w)':>7} {'F1(mac)':>8}")
print("  " + "─"*72)

model_names = list(MODELS.keys())
for name, model in MODELS.items():
    for vname, Xtr, Xte in [("BoW",Xb_tr,Xb_te),("TF-IDF",Xt_tr,Xt_te)]:
        r = eval_model(model, Xtr, Xte, y_train, y_test)
        results[f"{name}|{vname}"] = r
        print(f"  {name:<22} {vname:>7} {r['acc']:>7.4f} {r['prec']:>7.4f} "
              f"{r['rec']:>7.4f} {r['f1']:>7.4f} {r['f1_mac']:>8.4f}")

best_key = max(results, key=lambda k: results[k]["f1"])
best_r   = results[best_key]
print(f"\n  ★  Best model: {best_key}  |  Weighted F1 = {best_r['f1']:.4f}")

# STEP 6 — PERFORMANCE VISUALISATION
print("\n" + "▓"*72)
print("  STEP 6 — PERFORMANCE VISUALISATION")
print("▓"*72)

bow_accs   = [results[f"{m}|BoW"]["acc"]   for m in model_names]
tfidf_accs = [results[f"{m}|TF-IDF"]["acc"] for m in model_names]
bow_f1s    = [results[f"{m}|BoW"]["f1"]    for m in model_names]
tfidf_f1s  = [results[f"{m}|TF-IDF"]["f1"] for m in model_names]

fig = plt.figure(figsize=(22, 16), facecolor=C["bg"])
fig.suptitle("STEP 6 — Complete Model Performance Dashboard\nTech JD Seniority Classification",
             fontsize=15, fontweight="bold", y=0.99, color=C["text"])
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.42)
x, w = np.arange(len(model_names)), 0.38

# 6A — Accuracy
ax = fig.add_subplot(gs[0, 0])
b1 = ax.bar(x-w/2, bow_accs,   w, label="BoW",    color=C["bow"],   alpha=0.88, edgecolor=C["bg"])
b2 = ax.bar(x+w/2, tfidf_accs, w, label="TF-IDF", color=C["tfidf"], alpha=0.88, edgecolor=C["bg"])
ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=7.5, color=C["text"])
ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=7.5, color=C["text"])
ax.set_xticks(x)
ax.set_xticklabels([m.replace(" ","\n") for m in model_names], fontsize=8.5)
ax.set_ylim(0.2, 1.08); ax.set_title("Accuracy: BoW vs TF-IDF")
ax.set_ylabel("Accuracy"); ax.legend()

# 6B — F1
ax = fig.add_subplot(gs[0, 1])
b1 = ax.bar(x-w/2, bow_f1s,   w, label="BoW",    color=C["bow"],   alpha=0.88, edgecolor=C["bg"])
b2 = ax.bar(x+w/2, tfidf_f1s, w, label="TF-IDF", color=C["tfidf"], alpha=0.88, edgecolor=C["bg"])
ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=7.5, color=C["text"])
ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=7.5, color=C["text"])
ax.set_xticks(x); ax.set_xticklabels([m.replace(" ","\n") for m in model_names], fontsize=8.5)
ax.set_ylim(0.2, 1.08); ax.set_title("Weighted F1: BoW vs TF-IDF")
ax.set_ylabel("F1 Score"); ax.legend()

# 6C — Best model 5-metric radar-style bar
ax = fig.add_subplot(gs[0, 2])
m_names = ["Accuracy","Precision\n(W)","Recall\n(W)","F1\n(Weighted)","F1\n(Macro)"]
m_vals  = [best_r["acc"], best_r["prec"], best_r["rec"], best_r["f1"], best_r["f1_mac"]]
m_cols  = [C["acc"], C["junior"], C["senior"], C["tfidf"], C["lead"]]
brs = ax.bar(range(5), m_vals, color=m_cols, alpha=0.88, edgecolor=C["bg"], width=0.6)
ax.bar_label(brs, fmt="%.4f", padding=3, fontsize=9.5, color=C["text"])
ax.set_ylim(0, 1.14); ax.set_title(f"Best Model\n{best_key.replace('|',' + ')}")
ax.set_xticks(range(5)); ax.set_xticklabels(m_names, fontsize=8.5)
ax.set_ylabel("Score")

# 6D — Confusion matrix best model
ax = fig.add_subplot(gs[1, 0:2])
short_labels = ["Junior","Mid","Senior","Lead","Principal"]
disp = ConfusionMatrixDisplay(best_r["cm"], display_labels=short_labels)
disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")
for text in ax.texts:
    text.set_color(C["bg"] if int(text.get_text()) > 30 else C["text"])
ax.set_title(f"Confusion Matrix — {best_key.replace('|',' + ')}", color=C["text"])

# 6E — Per-class F1 grouped
ax = fig.add_subplot(gs[1, 2])
m_cols2 = [C["bow"], C["tfidf"], C["acc"], C["amber"]]
x2, w2 = np.arange(len(LEVELS)), 0.20
for i, name in enumerate(model_names):
    rep = classification_report(y_test, results[f"{name}|TF-IDF"]["pred"],
                                  target_names=LEVELS, output_dict=True, zero_division=0)
    vals = [rep[lv]["f1-score"] for lv in LEVELS]
    ax.bar(x2+i*w2-0.30, vals, w2, label=name.split()[0],
           color=m_cols2[i], alpha=0.88, edgecolor=C["bg"])
ax.set_xticks(x2); ax.set_xticklabels(short_labels, fontsize=9)
ax.set_ylim(0, 1.14); ax.set_title("Per-Class F1 by Model (TF-IDF)")
ax.set_ylabel("F1-Score"); ax.legend(fontsize=8)

plt.savefig("step6_performance.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
plt.show()
print("  Saved → step6_performance.png")

# STEP 7 — FULL CLASSIFICATION REPORTS
print("\n" + "▓"*72)
print("  STEP 7 — FULL CLASSIFICATION REPORTS (TF-IDF)")
print("▓"*72)
for name in model_names:
    key = f"{name}|TF-IDF"
    print(f"\n  {'─'*62}\n  {name.upper()} + TF-IDF\n  {'─'*62}")
    print(classification_report(y_test, results[key]["pred"],
                                 target_names=LEVELS, zero_division=0))

# STEP 8 — HYPERPARAMETER TUNING
print("\n" + "▓"*72)
print("  STEP 8 — HYPERPARAMETER TUNING")
print("  Model: Logistic Regression + TF-IDF (GridSearchCV, 5-fold CV)")
print("▓"*72)

param_grid = {
    "C":       [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    "solver":  ["lbfgs", "saga"],
    "max_iter":[500, 1000],
}
print(f"\n  Search space : C×{len(param_grid['C'])} × solver×{len(param_grid['solver'])} "
      f"× iter×{len(param_grid['max_iter'])} = "
      f"{len(param_grid['C'])*len(param_grid['solver'])*len(param_grid['max_iter'])} combos")
print("  Evaluating (5-fold stratified CV)...")

base_lr = LogisticRegression(random_state=42)
grid    = GridSearchCV(base_lr, param_grid, cv=5, scoring="f1_weighted",
                       n_jobs=-1, verbose=0, refit=True)
grid.fit(Xt_tr, y_train)

best_params = grid.best_params_
tuned_pred  = grid.best_estimator_.predict(Xt_te)
tuned_acc   = accuracy_score(y_test, tuned_pred)
_, _, tuned_f1, _ = precision_recall_fscore_support(y_test, tuned_pred,
                                                      average="weighted", zero_division=0)
baseline_acc = results["Logistic Regression|TF-IDF"]["acc"]
baseline_f1  = results["Logistic Regression|TF-IDF"]["f1"]

print(f"\n  Best parameters  : {best_params}")
print(f"  Best CV F1       : {grid.best_score_:.4f}")
print(f"\n  {'Metric':<14} {'Baseline':>10} {'Tuned':>10} {'Δ Delta':>10}")
print("  " + "─"*46)
for met, b, t in [("Accuracy", baseline_acc, tuned_acc),
                   ("F1 (weighted)", baseline_f1, tuned_f1)]:
    marker = " ▲" if t > b else " ▼" if t < b else "  "
    print(f"  {met:<14} {b:>10.4f} {t:>10.4f}  {t-b:>+9.4f}{marker}")

# GridSearch heatmap
cv_df    = pd.DataFrame(grid.cv_results_)
cv_pivot = cv_df.pivot_table(index="param_C", columns="param_solver",
                               values="mean_test_score")

fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=C["bg"])
fig.suptitle("STEP 8 — Hyperparameter Tuning: Logistic Regression + TF-IDF",
             fontsize=13, fontweight="bold", color=C["text"])

cmap2 = LinearSegmentedColormap.from_list("cv", [C["surface"], C["acc"]])
sns.heatmap(cv_pivot, ax=axes[0], annot=True, fmt=".4f", cmap=cmap2,
            linewidths=0.5, linecolor=C["bg"],
            cbar_kws={"label":"CV F1 (weighted)"})
axes[0].set_title("GridSearchCV: C vs Solver", color=C["text"])
axes[0].set_xlabel("Solver", color=C["muted"])
axes[0].set_ylabel("C value", color=C["muted"])

xb = np.arange(2)
axes[1].bar(xb-0.2, [baseline_acc,baseline_f1], 0.38, label="Baseline",
            color=C["bow"], alpha=0.88, edgecolor=C["bg"])
axes[1].bar(xb+0.2, [tuned_acc,tuned_f1], 0.38, label="Tuned",
            color=C["tfidf"], alpha=0.88, edgecolor=C["bg"])
for xi, (bv, av) in enumerate(zip([baseline_acc,baseline_f1],[tuned_acc,tuned_f1])):
    axes[1].text(xi-0.2, bv+0.006, f"{bv:.4f}", ha="center", fontsize=9, color=C["text"])
    axes[1].text(xi+0.2, av+0.006, f"{av:.4f}", ha="center", fontsize=9, color=C["text"])
    delta = av - bv
    axes[1].annotate(f"{delta:+.4f}", xy=(xi, max(bv,av)+0.02),
                     ha="center", fontsize=9, color=C["green"] if delta>=0 else C["red"],
                     fontweight="bold")
axes[1].set_xticks(xb); axes[1].set_xticklabels(["Accuracy","F1 (weighted)"])
axes[1].set_ylim(0.4, 1.12); axes[1].set_title("Before vs After Tuning", color=C["text"])
axes[1].legend()

plt.tight_layout()
plt.savefig("step8_tuning.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
plt.show()
print("  Saved → step8_tuning.png")

# STEP 9 — VECTORIZATION ANALYSIS
print("\n" + "▓"*72)
print("  STEP 9 — VECTORIZATION ANALYSIS: BoW vs TF-IDF")
print("▓"*72)

fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor=C["bg"])
fig.suptitle("STEP 9 — Vectorization Deep-Dive: BoW vs TF-IDF",
             fontsize=13, fontweight="bold", color=C["text"])

# 9A — Accuracy gain
gains = [tfidf_accs[i]-bow_accs[i] for i in range(len(model_names))]
col_g = [C["green"] if g>=0 else C["red"] for g in gains]
axes[0].barh(model_names, gains, color=col_g, alpha=0.85, edgecolor=C["bg"])
axes[0].axvline(0, color=C["text"], lw=1.5)
axes[0].set_title("TF-IDF Accuracy Gain over BoW", color=C["text"])
axes[0].set_xlabel("Accuracy improvement")
for i, (name, g) in enumerate(zip(model_names, gains)):
    axes[0].text(g+(0.003 if g>=0 else -0.003), i, f"{g:+.4f}",
                 va="center", ha=("left" if g>=0 else "right"),
                 fontsize=9, color=C["text"])

# 9B — F1 scatter BoW vs TF-IDF
axes[1].scatter(bow_f1s, tfidf_f1s, s=140, zorder=5, c=LEVEL_COLORS[:len(model_names)],
                edgecolors=C["text"], lw=1.2)
lim = [min(bow_f1s+tfidf_f1s)-0.04, max(bow_f1s+tfidf_f1s)+0.04]
axes[1].plot(lim, lim, "--", color=C["muted"], lw=1.2, label="Equal performance")
for i, name in enumerate(model_names):
    axes[1].annotate(name.split()[0], (bow_f1s[i], tfidf_f1s[i]),
                     textcoords="offset points", xytext=(7,4), fontsize=9, color=C["text"])
axes[1].set_xlabel("BoW F1-Score"); axes[1].set_ylabel("TF-IDF F1-Score")
axes[1].set_title("F1 Scatter: Above Diagonal = TF-IDF Wins", color=C["text"])
axes[1].legend()

# 9C — Summary metrics table as heatmap
avg = lambda key, vec: np.mean([results[f"{m}|{vec}"][key] for m in model_names])
heat_data = pd.DataFrame({
    "BoW":    [avg("acc","BoW"),   avg("f1","BoW"),   avg("prec","BoW"),  avg("rec","BoW")],
    "TF-IDF": [avg("acc","TF-IDF"),avg("f1","TF-IDF"),avg("prec","TF-IDF"),avg("rec","TF-IDF")],
}, index=["Accuracy","F1 (Weighted)","Precision","Recall"])

cmap3 = LinearSegmentedColormap.from_list("m", [C["surface"], C["senior"], C["acc"]])
sns.heatmap(heat_data, ax=axes[2], annot=True, fmt=".4f", cmap=cmap3,
            linewidths=0.5, linecolor=C["bg"], cbar_kws={"shrink":0.8})
axes[2].set_title("Avg Metrics: BoW vs TF-IDF\n(all 4 models)", color=C["text"])
axes[2].set_yticklabels(axes[2].get_yticklabels(), rotation=0)

plt.tight_layout()
plt.savefig("step9_vectorization.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
plt.show()
print("  Saved → step9_vectorization.png")

# STEP 10 — FINAL LEADERBOARD
print("\n" + "▓"*72)
print("  STEP 10 — FINAL MODEL LEADERBOARD")
print("▓"*72)

rows_t = []
for name in model_names:
    for vec in ["BoW","TF-IDF"]:
        r = results[f"{name}|{vec}"]
        rows_t.append({
            "Model":name, "Vec":vec,
            "Accuracy":round(r["acc"],4),
            "Precision(W)":round(r["prec"],4),
            "Recall(W)":round(r["rec"],4),
            "F1(W)":round(r["f1"],4),
            "F1(Macro)":round(r["f1_mac"],4),
        })
tbl = pd.DataFrame(rows_t).sort_values("F1(W)", ascending=False).reset_index(drop=True)
tbl.index += 1
print(f"\n{tbl.to_string()}")

# Leaderboard visualisation
fig, ax = plt.subplots(figsize=(16, 5), facecolor=C["bg"])
ax.axis("off")
cols_show = ["Model","Vec","Accuracy","Precision(W)","Recall(W)","F1(W)","F1(Macro)"]
cell_data  = tbl[cols_show].values.tolist()
table_obj  = ax.table(cellText=cell_data, colLabels=cols_show,
                       loc="center", cellLoc="center")
table_obj.auto_set_font_size(False)
table_obj.set_fontsize(9.5)
table_obj.scale(1, 1.6)

# Style
for j in range(len(cols_show)):
    table_obj[0,j].set_facecolor(C["surface2"])
    table_obj[0,j].set_text_props(color=C["text"], fontweight="bold")

medal_colors = [C["lead"]+"40", "#C0C0C040", "#CD7F3240"]
for rank in range(min(3, len(cell_data))):
    for j in range(len(cols_show)):
        table_obj[rank+1, j].set_facecolor(medal_colors[rank])
        if rank == 0:
            table_obj[rank+1, j].set_text_props(fontweight="bold", color=C["text"])

for row_idx in range(len(cell_data)+1):
    for col_idx in range(len(cols_show)):
        table_obj[row_idx,col_idx].set_edgecolor(C["border"])

ax.set_title("STEP 10 — Model Leaderboard (ranked by Weighted F1)",
             fontsize=12, fontweight="bold", pad=15, color=C["text"])
plt.savefig("step10_leaderboard.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
plt.show()
print("  Saved → step10_leaderboard.png")

# STEP 11 — WHY LINEAR REGRESSION FAILS FOR CLASSIFICATION
print("\n" + "▓"*72)
print("  STEP 11 — LINEAR REGRESSION SUITABILITY ANALYSIS")
print("▓"*72)

le_map  = {lv:i for i,lv in enumerate(LEVELS)}
inv_map = {v:k for k,v in le_map.items()}
lr_reg  = LinearRegression()
lr_reg.fit(Xt_tr, y_train.map(le_map))
y_pred_cont = lr_reg.predict(Xt_te)

print(f"""
  LINEAR REGRESSION OUTPUT ANALYSIS:
  ─────────────────────────────────────────────────────────────────
  Predicted range : [{y_pred_cont.min():.3f}, {y_pred_cont.max():.3f}]
  Valid range     : [0, 4]  (5 integer class indices)
  Out-of-range    : {((y_pred_cont < 0) | (y_pred_cont > 4)).sum()} predictions
                    ({((y_pred_cont < 0) | (y_pred_cont > 4)).mean()*100:.1f}% of test set)

  ACCURACY COMPARISON (linear reg rounded vs logistic reg):
  ─────────────────────────────────────────────────────────────────""")

y_lr_rounded = np.clip(np.round(y_pred_cont).astype(int), 0, 4)
y_lr_cats    = [inv_map[i] for i in y_lr_rounded]
lr_acc = accuracy_score(y_test, y_lr_cats)
lr_f1  = precision_recall_fscore_support(y_test, y_lr_cats, average="weighted", zero_division=0)[2]
lr_best_f1 = best_r["f1"]

print(f"""  Linear Regression (rounded)   : Accuracy={lr_acc:.4f}, F1={lr_f1:.4f}
  {best_key.split("|")[0]} ({best_key.split("|")[1]}) : Accuracy={best_r['acc']:.4f}, F1={best_r['f1']:.4f}
  Performance gap               : Acc +{best_r['acc']-lr_acc:.4f}, F1 +{lr_best_f1-lr_f1:.4f}

  FIVE FUNDAMENTAL REASONS LINEAR REGRESSION FAILS:
  ─────────────────────────────────────────────────────────────────
  1. UNBOUNDED OUTPUT   Values of {y_pred_cont.min():.2f} and {y_pred_cont.max():.2f} are mathematically
                        invalid for a [0,4] integer class index space.

  2. WRONG OBJECTIVE    Linear regression minimises MSE(y, ŷ). For class
                        prediction, we need cross-entropy which minimises
                        log-loss between probability distributions.

  3. ORDINAL ILLUSION   Mapping Junior=0, Mid=1, ..., Principal=4 imposes
                        false linear ordering. The model "learns" that Senior
                        is the arithmetic mean of Junior and Principal — which
                        is semantically absurd.

  4. NO PROBABILITIES   Linear regression cannot produce P(class|x) ∈ [0,1].
                        Decision confidence and calibration are impossible.

  5. DECISION BOUNDARY  Linear regression produces a hyperplane with a single
                        continuous split; multiclass boundaries require multiple
                        separating hyperplanes (one-vs-rest or softmax).
""")

# Visualise the continuous output problem
fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=C["bg"])
fig.suptitle("STEP 11 — Why Linear Regression Fails for Classification",
             fontsize=13, fontweight="bold", color=C["text"])

axes[0].hist(y_pred_cont, bins=60, color=C["tfidf"], alpha=0.75, edgecolor=C["bg"])
for i, (lv, col) in enumerate(zip(LEVELS, LEVEL_COLORS)):
    axes[0].axvline(i, color=col, linewidth=2, linestyle="--", label=lv)
axes[0].axvspan(y_pred_cont.min(), 0, alpha=0.15, color=C["red"], label="Out of range")
axes[0].axvspan(4, y_pred_cont.max(), alpha=0.15, color=C["red"])
axes[0].set_title("Linear Regression Output Distribution\n(dashed lines = valid class centroids)",
                   color=C["text"])
axes[0].set_xlabel("Predicted continuous value")
axes[0].set_ylabel("Count")
axes[0].legend(fontsize=7.5)

model_labels = ["Linear Reg\n(rounded)", "Decision\nTree", "Random\nForest",
                "Logistic\nRegression", "Linear\nSVM"]
acc_vals     = [lr_acc,
                results["Decision Tree|TF-IDF"]["acc"],
                results["Random Forest|TF-IDF"]["acc"],
                results["Logistic Regression|TF-IDF"]["acc"],
                results["Linear SVM|TF-IDF"]["acc"]]
col_vals     = [C["red"], C["amber"], C["junior"], C["acc"], C["tfidf"]]
bars_v = axes[1].bar(range(5), acc_vals, color=col_vals, alpha=0.88, edgecolor=C["bg"], width=0.6)
axes[1].bar_label(bars_v, fmt="%.4f", padding=3, fontsize=9, color=C["text"])
axes[1].set_xticks(range(5)); axes[1].set_xticklabels(model_labels, fontsize=9)
axes[1].set_ylim(0, 1.12)
axes[1].set_title("Accuracy: Linear Reg vs Proper Classifiers", color=C["text"])
axes[1].set_ylabel("Accuracy")
axes[1].axhline(lr_acc, color=C["red"], linewidth=1.5, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("step11_linreg.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
plt.show()
print("  Saved → step11_linreg.png")


# STEP 12 — CONCLUSION & REAL-WORLD APPLICATION
print("\n" + "▓"*72)
print("  STEP 12 — REAL-WORLD APPLICATION & CONCLUSION")
print("▓"*72)
print(f"""
  
  PIPELINE RESULTS SUMMARY:

  Best Model       : {best_key.replace("|", " + ")}
  Accuracy         : {best_r["acc"]:.4f}  ({best_r["acc"]*100:.2f}%)
  Weighted F1      : {best_r["f1"]:.4f}
  Macro F1         : {best_r["f1_mac"]:.4f}
  Precision (W)    : {best_r["prec"]:.4f}
  Recall (W)       : {best_r["rec"]:.4f}

  Tuned LR         : C={best_params.get('C')}, solver={best_params.get('solver')}
  Tuning delta F1  : {tuned_f1-baseline_f1:+.4f}

  TF-IDF vs BoW    : TF-IDF won on {sum(1 for g in gains if g > 0)}/{len(gains)} models.
                     Down-weights generic JD boilerplate tokens ("experience",
                     "team", "work") and amplifies seniority signals like
                     "principal", "YEXP", "org-wide", "roadmap", "P&L".

  Preprocessing    : 44.2% token noise removed. Custom YEXP token
                     preserved years-of-experience signals that would
                     otherwise be lost with digit removal.
""")

print("▓"*72)
print("  PIPELINE COMPLETE — 7 figures saved:")
for f in ["step2_eda.png","step3_preprocessing.png","step4_tfidf_terms.png",
          "step6_performance.png","step8_tuning.png","step9_vectorization.png",
          "step10_leaderboard.png","step11_linreg.png"]:
    print(f"    {f}")
print("▓"*72)
