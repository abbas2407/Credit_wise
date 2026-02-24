import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import  train_test_split

data=pd.read_csv("loan_approval_data.csv")

## HANDLE MISSING DATA

# Filling missing value in categorical and numerical column
categorical_cols=data.select_dtypes(include=["object"]).columns
numerical_cols=data.select_dtypes(include=["number"]).columns

from sklearn.impute import SimpleImputer
# for numerical col
num_imp=SimpleImputer(strategy="mean")
data[numerical_cols]=num_imp.fit_transform(data[numerical_cols])
#for categorical col
cat_imp=SimpleImputer(strategy="most_frequent")
data[categorical_cols]=cat_imp.fit_transform(data[categorical_cols])

data.isnull().sum()


# EDA
#BALANCED DATA
#we have to see that data is balanced or not
value_c=data["Loan_Approved"].value_counts()
plt.pie(value_c,labels=["No","yes"],autopct="%1.1f%%")
plt.title("is data balanced or not ?")

#analayze categories
# gender=data["Gender"].value_counts()
# ax=sns.barplot(gender)
# ax.bar_label(ax.containers[0])

edu=data["Education_Level"].value_counts()
ax=sns.barplot(edu)
ax.bar_label(ax.containers[0])

"""we can also analyze different categories with this method"""

 #income analayze
sns.histplot(
    data=data,
    x="Applicant_Income",
    bins=20
 )

 #outlier detection -BOX PLOTS
sns.boxplot(
    data=data,
    x="Loan_Approved",
    y="Applicant_Income"

)

fig,axes=plt.subplots(2,2)

sns.boxplot(ax=axes[0,0],data=data,x="Loan_Approved",y="Applicant_Income")
sns.boxplot(ax=axes[0,1],data=data,x="Loan_Approved",y="Credit_Score")
sns.boxplot(ax=axes[1,0],data=data,x="Loan_Approved",y="DTI_Ratio")
sns.boxplot(ax=axes[1,1],data=data,x="Loan_Approved",y="Savings")

plt.tight_layout()

def check_loan_eligibility(credit_score):
    if credit_score < 0 or credit_score > 900:
        return "Invalid credit score"
    elif credit_score >= 750:
        return "Loan Approved"
    elif credit_score >= 650:
        return "Manual Review Required"
    else:
        return "Loan Rejected"

score = int(input("Enter credit score: "))
result = check_loan_eligibility(score)
print(result)


# CREDIT SCORE WITH LOAN APPROVED
sns.histplot(
    data=data,
    x="Credit_Score",
    hue="Loan_Approved",
    bins=20,
    multiple="dodge"
)

#REMOVING APPLICANT ID
data=data.drop(["Applicant_ID"],axis=1)

# ENCODING  
""" LABELENCODER: ORDINAL VALUE, LIKE LEVELS UNDER,POST,PHD
ONEHOT ENCODER : NOMINAL VALUE"""
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
le=LabelEncoder()
data["Education_Level"]=le.fit_transform(data["Education_Level"])
data["Loan_Approved"]=le.fit_transform(data["Loan_Approved"])
data.head()

cols=["Employment_Status","Marital_Status","Loan_Purpose","Property_Area","Gender","Employer_Category"]

ohe=OneHotEncoder(drop="first",sparse_output=False,handle_unknown="ignore")

encoded=ohe.fit_transform(data[cols])

encoded_df=pd.DataFrame(encoded,columns=ohe.get_feature_names_out(cols),index=data.index)

ohe.get_feature_names_out(cols)

data=pd.concat([data.drop(columns=cols),encoded_df],axis=1)

# CO RELATION 

num_cols=data.select_dtypes("number")
corr_matr=num_cols.corr()

plt.figure(figsize=(15,8))
sns.heatmap(
    corr_matr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)
num_cols.corr()["Loan_Approved"].sort_values(ascending=False)

# FEATURE SCALING
X=data.drop(["Loan_Approved"],axis=1)
y=data["Loan_Approved"]

from sklearn.model_selection import  train_test_split

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

from sklearn.preprocessing import StandardScaler

scaler=StandardScaler()
X_train_s=scaler.fit_transform(X_train)
X_test_s=scaler.transform(X_test)

# MODEL TRAINING

# Logistic regression

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

log_model = LogisticRegression()
log_model.fit(X_train_s, y_train)

y_pred = log_model.predict(X_test_s)

# Evaluation
print("Logistic Regression Model")
print("Precision: ", precision_score(y_test, y_pred))
print("Recall: ", recall_score(y_test, y_pred))
print("F1 score: ", f1_score(y_test, y_pred))
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("CM: ", confusion_matrix(y_test, y_pred))

# Naive Bayes

from sklearn.naive_bayes import GaussianNB

nb_model = GaussianNB()
nb_model.fit(X_train_s, y_train)

y_pred = nb_model.predict(X_test_s)

# Evaluation
print("Naive Bayes Model")
print("Precision: ", precision_score(y_test, y_pred))
print("Recall: ", recall_score(y_test, y_pred))
print("F1 score: ", f1_score(y_test, y_pred))
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("CM: ", confusion_matrix(y_test, y_pred))

# KNN

from sklearn.neighbors import KNeighborsClassifier

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_s, y_train)

y_pred = knn_model.predict(X_test_s)

# Evaluation
print("KNN Model")
print("Precision: ", precision_score(y_test, y_pred))
print("Recall: ", recall_score(y_test, y_pred))
print("F1 score: ", f1_score(y_test, y_pred))
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("CM: ", confusion_matrix(y_test, y_pred))






#add or transform feature
data["DTI_Ratio_s"]=data["DTI_Ratio"]**2
data["Credit_Score_s"]=data["Credit_Score"]**2
data["Applicant_Income_log"]=np.log1p(data["Applicant_Income"])            #Only For Skewed data

x=data.drop(columns=["Loan_Approved","Credit_Score","DTI_Ratio"])
y=data["Loan_Approved"]


