from django.shortcuts import render, redirect
from django.contrib.auth.models import User
from django.contrib.auth import authenticate, login, logout
import joblib, numpy as np, pandas as pd, warnings, threading
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score


def _build_models():
    return {
        'Logistic Regression': Pipeline([('s', StandardScaler()), ('c', LogisticRegression(max_iter=1000))]),
        'Decision Tree':       DecisionTreeClassifier(),
        'Random Forest':       RandomForestClassifier(),
        'KNN':                 Pipeline([('s', StandardScaler()), ('c', KNeighborsClassifier())]),
        'SVM':                 Pipeline([('s', StandardScaler()), ('c', SVC())]),
        'Naive Bayes':         GaussianNB(),
    }


def _train_air_models():
    data = pd.read_csv('City_Types.csv').drop(['Date', 'City'], axis=1).rename(columns={'PM2.5': 'PM25'})
    data['Type'] = data['Type'].map({'Industrial': 1, 'Residential': 0})
    X, y = data.drop('Type', axis=1), data['Type']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    results = {}
    for name, m in _build_models().items():
        m.fit(X_train, y_train)
        acc = round(accuracy_score(y_test, m.predict(X_test)) * 100, 2)
        results[name] = acc
    return results, max(results, key=results.get)


def _train_cinnamon_models():
    data = pd.read_csv('improved_cinnamon_dataset.csv')
    X = data.drop(['Sample_ID', 'label'], axis=1)
    y_enc = data['label'].values  # already encoded: 0=Low, 1=Medium, 2=High

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, m in _build_models().items():
        acc = round(cross_val_score(m, X, y_enc, cv=cv, scoring='accuracy').mean() * 100, 2)
        results[name] = acc

    priority = ['Random Forest', 'SVM', 'KNN', 'Logistic Regression', 'Decision Tree', 'Naive Bayes']
    top = max(results.values())
    best = next((p for p in priority if results.get(p) == top), max(results, key=results.get))
    return results, best


# ── Load prediction models immediately ────────────────────────────────────────
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    air_model      = joblib.load('best_model.pkl')
    cinnamon_model = joblib.load('cinnamon_model.pkl')

# ── Train accuracy models in background so server starts fast ─────────────────
air_accuracies      = None
air_best            = None
cinnamon_accuracies = None
cinnamon_best       = None
_training_done      = False

def _background_train():
    global air_accuracies, air_best, cinnamon_accuracies, cinnamon_best, _training_done
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        air_accuracies,      air_best      = _train_air_models()
        cinnamon_accuracies, cinnamon_best = _train_cinnamon_models()
    _training_done = True

threading.Thread(target=_background_train, daemon=True).start()


# ── Auth ──────────────────────────────────────────────────────────────────────

def register_user(request):
    if request.method == 'POST':
        username = request.POST['username']
        password = request.POST['password']
        if User.objects.filter(username=username).exists():
            return render(request, 'register.html', {'error': 'Username already taken'})
        User.objects.create_user(username=username, password=password)
        return redirect('login')
    return render(request, 'register.html')


def login_user(request):
    if request.user.is_authenticated:
        return redirect('home')
    if request.method == 'POST':
        user = authenticate(request, username=request.POST['username'], password=request.POST['password'])
        if user:
            login(request, user)
            return redirect('home')
        return render(request, 'login.html', {'error': 'Invalid username or password'})
    return render(request, 'login.html')


def logout_user(request):
    logout(request)
    return redirect('login')


# ── Pages ─────────────────────────────────────────────────────────────────────

def home(request):
    if not request.user.is_authenticated:
        return redirect('login')
    return render(request, 'dashboard.html')


def air_quality(request):
    if not request.user.is_authenticated:
        return redirect('login')
    result = None
    if request.method == 'POST':
        try:
            co   = float(request.POST.get('co'))
            no2  = float(request.POST.get('no2'))
            so2  = float(request.POST.get('so2'))
            o3   = float(request.POST.get('o3'))
            pm25 = float(request.POST.get('pm25'))
            pm10 = float(request.POST.get('pm10'))
            pred = air_model.predict(np.array([[co, no2, so2, o3, pm25, pm10]]))[0]
            result = 'Industrial Area' if pred == 1 else 'Residential Area'
        except Exception:
            result = 'ERROR'
    show_acc = result and result != 'ERROR' and _training_done
    return render(request, 'air_quality.html', {
        'result': result,
        'accuracies': air_accuracies if show_acc else None,
        'best': air_best if show_acc else None,
        'training': not _training_done,
    })


def cinnamon(request):
    if not request.user.is_authenticated:
        return redirect('login')
    result = None
    if request.method == 'POST':
        try:
            moisture = float(request.POST.get('moisture'))
            ash      = float(request.POST.get('ash'))
            volatile = float(request.POST.get('volatile'))
            acid     = float(request.POST.get('acid'))
            chromium = float(request.POST.get('chromium'))
            coumarin = float(request.POST.get('coumarin'))
            pred = cinnamon_model.predict(np.array([[moisture, ash, volatile, acid, chromium, coumarin]]))[0]
            result = {0: 'Low Quality', 1: 'Medium Quality', 2: 'High Quality'}.get(int(pred), 'Unknown')
        except Exception:
            result = 'ERROR'
    show_acc = result and result != 'ERROR' and _training_done
    return render(request, 'cinnamon.html', {
        'result': result,
        'accuracies': cinnamon_accuracies if show_acc else None,
        'best': cinnamon_best if show_acc else None,
        'training': not _training_done,
    })
