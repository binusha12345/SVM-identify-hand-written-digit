<div align="center">

# 🎓 **Deep Learning Essentials — Assignment 01**  
## 🧠 **Support Vector Machine (SVM) for Handwritten Digit Recognition**

<br>

![University of Pennsylvania](https://img.shields.io/badge/University%20of%20Pennsylvania-Penn-011F5E?style=for-the-badge&logo=google-scholar&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Essentials-FF6F00?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Data%20Processing-013243?style=for-the-badge&logo=numpy&logoColor=white)

<br>

> 🏛️ **Conducted by the University of Pennsylvania**  
> *A comprehensive exploration of Support Vector Machines applied to the classic MNIST handwritten digit recognition problem.*

<br>

---

</div>

---

## 📑 **Table of Contents**

1. [🎯 Project Overview](#-project-overview)
2. [📖 Background](#-background)
3. [📊 Dataset: MNIST](#-dataset-mnist)
4. [🧠 Model: Support Vector Machine](#-model-support-vector-machine)
5. [📝 Assignment Tasks](#-assignment-tasks)
6. [📸 Evidence & Screenshots](#-evidence--screenshots)
7. [🛠️ Tech Stack & Libraries](#%EF%B8%8F-tech-stack--libraries)
8. [🚀 Getting Started](#-getting-started)
9. [📈 Results & Expected Outcomes](#-results--expected-outcomes)
10. [👨‍🎓 Course Information](#-course-information)
11. [📄 License](#-license)

---

## 🎯 **Project Overview**

| **Field** | **Details** |
|:----------|:------------|
| 🏛️ **Institution** | **University of Pennsylvania** (UPenn) |
| 📚 **Course** | Deep Learning Essentials |
| 📝 **Assignment** | Assignment 01 — Support Vector Machine (SVM) |
| 🎯 **Objective** | Train an SVM to classify handwritten digits (0–9) from the MNIST dataset with **≥ 95% accuracy** |
| 🧪 **Techniques** | Data loading, subsampling, SVM classification, hyperparameter optimization via GridSearchCV |

---

### 🚀 **Project Mission**

> 🎯 **"To train a Support Vector Machine (SVM) model using the MNIST handwritten digit dataset to classify digits 0–9 with over 95% accuracy, while leveraging hyperparameter optimization techniques (GridSearchCV) to maximize model performance."**

### 🔭 **Project Vision**

> 👁️ *"To give computers the ability to see and understand handwritten digits — bringing Artificial Intelligence closer to reality by mimicking the human visual recognition process through machine learning."*

---

## 📖 **Background**

### 🤖 **What is Computer Vision?**

One of the most crucial challenges in Deep Learning is granting computers the ability to **"see"** and **"understand"** images. This falls under the domain of **Computer Vision**. As human beings, we recognize objects around us effortlessly because we have seen them before. However, teaching computers this ability requires vast datasets — for instance, the **ImageNet** database was created with over **14 million image samples** to train computers in image classification.

### 🧮 **What is an SVM?**

A **Support Vector Machine (SVM)** is a powerful supervised learning algorithm that solves an optimization problem for **maximizing the margin between two classes**. Given a binary classification problem where:
- $(x_i, y_i)$ are the data points and ground-truth labels respectively
- $y_i \in \{-1, 1\}$ (labels can be either -1 or 1)

The SVM finds a **hyper-plane** (a plane in higher dimensions) that separates the data such that all examples with label $y_i = +1$ lie on one side and all examples with label $y_i = -1$ lie on the other.

> 📐 *The offset parameter can be eliminated by appending a 1 to the data, i.e., feeding in $x' = [x, 1]$ as the data with the same labels.*

---

## 📊 **Dataset: MNIST**

### 🏛️ **What is MNIST?**

**MNIST** (Modified National Institute of Standards and Technology) is a large database of **handwritten digits** (0–9) used to train machine learning models for digit identification.

### 📜 **Historical Significance**

> 📬 The MNIST dataset was originally created to expedite the processing of **postal letter sorting** in the **United States Postal Service (USPS)** by automating the identification of **pin codes**. It represents one of the earliest and most successful attempts at teaching machines to learn from images of handwritten digits.

### 📋 **Dataset Specifications**

| **Property** | **Value** |
|:-------------|:----------|
| 📦 **Total Images** | **70,000** |
| 🏋️ **Training Samples** | **60,000** |
| 🧪 **Testing Samples** | **10,000** |
| 📐 **Image Dimensions** | **28 × 28 pixels** |
| 📏 **Feature Vector Size** | **784 pixels** (flattened) |
| 🔢 **Classes** | **10** (digits 0–9) |
| ⚖️ **Class Distribution** | Near-equal but not perfectly balanced |

> ⚠️ *The dataset is not perfectly equally distributed. There may be ~6,700 samples of one digit and ~7,200 of another. This is part of why we perform **subsampling** in this assignment.*

---

## 🧠 **Model: Support Vector Machine**

### 🔬 **How SVM Works**

An SVM works by finding the **optimal hyperplane** that maximizes the **margin** between different classes. The key concepts include:

| **Concept** | **Description** |
|:------------|:----------------|
| 🔲 **Hyperplane** | A decision boundary that separates different classes |
| ↔️ **Margin** | The distance between the hyperplane and the nearest data points (support vectors) |
| 📌 **Support Vectors** | The critical data points that define the position of the hyperplane |
| 🧩 **Kernel Trick** | A technique to map data into higher dimensions for non-linear separation |
| ⚖️ **Regularization (C)** | Controls the trade-off between maximizing margin and minimizing classification error |
| 🎯 **Gamma (γ)** | Controls the influence of individual training samples in RBF/Gaussian kernels |

### 🛠️ **Libraries Used**

We use the **scikit-learn** library to implement the SVM model:

```python
from sklearn import svm
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import confusion_matrix
```

---

## 📝 **Assignment Tasks**

### ✅ **Task 1: 📥 Load Data**

Load the MNIST dataset from CSV files into numpy arrays:

```python
labels = np.loadtxt('mnist_labels.csv', delimiter=',', dtype=int)
features = np.loadtxt('mnist_features.csv', delimiter=',', dtype=float)
```

| **Variable** | **Shape** | **Description** |
|:-------------|:----------|:----------------|
| `features` | (70,000, 784) | 70,000 flattened 28×28 pixel images |
| `labels` | (70,000,) | Corresponding digit labels (0–9) |

---

### ✅ **Task 2: 👁️ View Sample Image**

Visualize sample images from the dataset to understand the data:

```python
plt.imshow(features[0].reshape((28, 28)))
```

---

### ✅ **Task 3: 📉 Subsampling**

Reduce the dataset from **70,000 → 10,000** samples to speed up training time while maintaining equal class representation (**1,000 images per digit**).

```python
def subsample(x, y):
    idx = []
    for i in range(10):
        idx.extend(np.where(y == i)[0][:1000])
    random.shuffle(idx)
    return x[idx], y[idx]
```

| **Before** | **After** |
|:-----------|:----------|
| 70,000 images | 10,000 images |
| Uneven class distribution | 1,000 images per digit |
| Slow training | Fast training |

---

### ✅ **Task 4: 🎯 Data Splitting**

Split the subsampled data into **training** and **testing** sets:

```python
x_train, x_test, y_train, y_test = train_test_split(
    features_subsampled, labels_subsampled, test_size=0.2, random_state=42
)
```

---

### ✅ **Task 5: 🏋️ SVM Training**

Train an SVM classifier with an RBF kernel on the training data:

```python
model = svm.SVC(kernel='rbf', gamma='scale', C=1.0)
model.fit(x_train, y_train)
```

---

### ✅ **Task 6: ⚡ Hyperparameter Optimization (GridSearchCV)**

Use **GridSearchCV** to find the optimal combination of hyperparameters:

```python
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.01, 0.001],
    'kernel': ['rbf']
}
grid_search = GridSearchCV(svm.SVC(), param_grid, cv=5)
grid_search.fit(x_train, y_train)
```

This systematically searches through **16 combinations** with **5-fold cross-validation** to find the best parameters.

---

### ✅ **Task 7: 📊 Evaluation**

Evaluate model performance using **accuracy** and **confusion matrix**:

```python
accuracy = model.score(x_test, y_test)
conf_matrix = confusion_matrix(y_test, y_pred)
```

---

## 📸 **Evidence & Screenshots**

Below are the screenshots demonstrating the successful execution of each step in the assignment pipeline:

<div align="center">

### 📥 **1. Data Loading**
<img src="images/1.png" alt="Data Loading" width="700"/>

---

### 👁️ **2. View Sample Image**
<img src="images/2.png" alt="View Sample Image" width="700"/>

---

### 📉 **3. Subsampling**
<img src="images/3.png" alt="Subsampling" width="700"/>

---

### 🎯 **4. Data Splitting**
<img src="images/4.png" alt="Data Splitting" width="700"/>

---

### 🏋️ **5. SVM Training**
<img src="images/5.png" alt="SVM Training" width="700"/>

---

### ⚡ **6. Hyperparameter Optimization (GridSearchCV)**
<img src="images/6.png" alt="GridSearchCV" width="700"/>

---

### 📊 **7. Evaluation & Results**
<img src="images/7.png" alt="Evaluation Results" width="700"/>

---

### ✅ **8. Final Output & Accuracy**
<img src="images/8.png" alt="Final Output" width="700"/>

</div>

---

## 🛠️ **Tech Stack & Libraries**

<div align="center">

| 🛠️ **Library** | 📋 **Purpose** | 📦 **Version** |
|:---------------:|:---------------|:--------------:|
| <img src="https://img.icons8.com/color/48/000000/python.png" width="20"/> **Python** | Core programming language | 3.x |
| <img src="https://img.icons8.com/color/48/000000/numpy.png" width="20"/> **NumPy** | Numerical computing & array operations | Latest |
| <img src="https://img.icons8.com/color/48/000000/pandas.png" width="20"/> **Pandas** | Data manipulation & CSV handling | Latest |
| <img src="https://scikit-learn.org/stable/_static/scikit-learn-logo-small.png" width="20"/> **scikit-learn** | SVM model, GridSearchCV, metrics | Latest |
| <img src="https://img.icons8.com/color/48/000000/plot.png" width="20"/> **Matplotlib** | Data visualization & image display | Latest |
| <img src="https://img.icons8.com/color/48/000000/opencv.png" width="20"/> **OpenCV** | Computer vision operations | Latest |

</div>

---

## 🚀 **Getting Started**

### 📋 **Prerequisites**

Ensure you have Python 3.x installed along with the required libraries:

```bash
pip install numpy pandas matplotlib opencv-python scikit-learn
```

### 📂 **Project Structure**

```
📁 d:/Deep Learning Essentials - Uni Pennalseniya/
├── 📄 dl_assignment_1.ipynb          # Main Jupyter Notebook
├── 📄 Assignment 01-SVM.pdf          # Assignment specification (Sinhala)
├── 📄 README.md                      # This file
├── 📄 mnist_features.csv             # MNIST feature data (70,000 × 784)
├── 📄 mnist_labels.csv               # MNIST label data (70,000)
└── 📁 images/                        # Evidence screenshots
    ├── 🖼️ 1.png                      # Data Loading
    ├── 🖼️ 2.png                      # View Sample Image
    ├── 🖼️ 3.png                      # Subsampling
    ├── 🖼️ 4.png                      # Data Splitting
    ├── 🖼️ 5.png                      # SVM Training
    ├── 🖼️ 6.png                      # GridSearchCV
    ├── 🖼️ 7.png                      # Evaluation & Results
    └── 🖼️ 8.png                      # Final Output & Accuracy
```

### ▶️ **Running the Project**

1. **Clone or navigate** to the project directory
2. **Launch Jupyter Notebook**:
   ```bash
   jupyter notebook dl_assignment_1.ipynb
   ```
3. **Run all cells** sequentially to execute the full pipeline:
   - Data Loading → Data Exploration → Subsampling → Train/Test Split → SVM Training → GridSearchCV → Evaluation

---

## 📈 **Results & Expected Outcomes**

### 🎯 **Target Performance**

| **Metric** | **Target** | **Expected Range** |
|:-----------|:-----------|:-------------------|
| ✅ **Accuracy** | ≥ **95%** | 95% – 98% |
| 📊 **Best Parameters (GridSearchCV)** | Optimal C & γ | Varies by run |
| 📉 **Confusion Matrix** | Minimal off-diagonal values | High diagonal values |

### 🔍 **What to Look For**

- The SVM with RBF kernel should achieve **high accuracy** on digit classification
- **GridSearchCV** will identify the optimal combination of `C` and `gamma` parameters
- The **confusion matrix** will reveal which digits are most commonly confused with each other
- Performance may vary slightly depending on the random subsample and train/test split

---

## 👨‍🎓 **Course Information**

<div align="center">

<br>

# 🎓 **University of Pennsylvania**

<img src="https://branding.web-resources.upenn.edu/sites/default/files/2021-10/UPENN%20SHIELD%20RGB_0.png" width="120" alt="UPenn Logo"/>

<br>

### **Deep Learning Essentials**

> *"A comprehensive introduction to the fundamentals of Deep Learning, covering neural networks, computer vision, and machine learning algorithms."*

| **Detail** | **Information** |
|:-----------|:----------------|
| 🏛️ **University** | **University of Pennsylvania** (Penn) |
| 🎓 **Program** | Deep Learning Essentials |
| 📝 **Assignment** | Assignment 01 — SVM for MNIST Digit Classification |
| 📅 **Semester** | Current Academic Year |
| 🌐 **Website** | [www.upenn.edu](https://www.upenn.edu) |

<br>

---

</div>

## 📄 **License**

This project is developed as part of the **Deep Learning Essentials** course at the **University of Pennsylvania**. The content and code are intended for educational purposes.

---

<div align="center">

<br>

### ⭐ **Thank You for Exploring This Project!** ⭐

> *"The goal is to turn data into information, and information into insight."* — **Carly Fiorina**

<br>

| 🏛️ | **University of Pennsylvania** | 🌐 | [www.upenn.edu](https://www.upenn.edu) |
|:---:|:---|---:|:---:|
| 💻 | **Deep Learning Essentials** | 📧 | Course Provided Material |

<br>

---

<p><sub>📝 Created with ❤️ for the UPenn Deep Learning Essentials Program</sub></p>

</div>