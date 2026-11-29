import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def evaluate_per_class(y_true,y_pred,class_names):
    metrics=[]
    epsilon=1e-9
    num_classes=len(class_names)
    f=np.zeros((len(class_names),len(class_names)))
    f[0,0]=np.sum((y_true==0)&(y_pred==0))
    f[0,1]=np.sum((y_true==0)&(y_pred==1))
    f[0,2]=np.sum((y_true==0)&(y_pred==2))
    f[1,0]=np.sum((y_true==1)&(y_pred==0))
    f[1,1]=np.sum((y_true==1)&(y_pred==1))
    f[1,2]=np.sum((y_true==1)&(y_pred==2))
    f[2,0]=np.sum((y_true==2)&(y_pred==0))
    f[2,1]=np.sum((y_true==2)&(y_pred==1))
    f[2,2]=np.sum((y_true==2)&(y_pred==2))
    p=np.diag(f)/(np.sum(f,axis=0)+epsilon)
    r=np.diag(f)/(np.sum(f,axis=1)+epsilon)
    f1=2*p*r/(p+r+epsilon)
    metrics=np.stack([p,r,f1],axis=1)
    return pd.DataFrame(metrics,index=class_names,columns=['Precision','Recall','F1'])

def zs(a):
    return np.argmax(np.bincount(a))

def assign_labels(X,centroids):
    a=np.linalg.norm(X[:,np.newaxis]-centroids[np.newaxis,:],axis=2)
    return np.argmin(a,axis=1)

def update_centroids(X,labels,k):
    a=np.zeros((k,X.shape[1]))
    for i in range(k):
        b=X[labels==i]
        if len(b)!=0:
            a[i]=np.mean(b,axis=0)
    return a

class KMeans:
    def __init__(self,k=3,max_iters=100,seed=42):
        self.k=k
        self.max_iters=max_iters
        self.seed=seed
        self.centroids=None
        self.wcss=0.0
    def fit(self,x):
        np.random.seed(self.seed)
        n,d=x.shape
        cl=np.zeros(n,dtype=int)
        c=x[np.random.choice(len(x),size=self.k,replace=False)]
        for i in range(self.max_iters):
            a=c
            b=assign_labels(x,a)
            c=update_centroids(x,b,self.k)
            d=np.linalg.norm(a-c,axis=1)
            if np.all(d<1e-2):
                break
        self.wcss=np.sum(np.min(np.sum((x[:,np.newaxis,:]-c[np.newaxis,:,:])**2,axis=2),axis=1))
        return b,self.wcss

def find_optimal_k(x,k_range):
    wcss_history=[]
    for k in k_range:
        km=KMeans(k=k,max_iters=100,seed=42)
        cl,w=km.fit(x)
        wcss_history.append(w)
    wcss_history=np.array(wcss_history)
    a=np.arange(0,len(wcss_history))
    x1=a[0]
    x2=a[-1]
    y1=wcss_history[0]
    y2=wcss_history[-1]
    dis=np.sqrt((y2-y1)**2+(x2-x1)**2)
    d=np.abs((y2-y1)*a-len(wcss_history)*wcss_history+len(wcss_history)*y1)/dis    
    return np.argmax(d)+1,wcss_history

def plot_WCSS(k,wcss_history):
    a=np.arange(1,len(wcss_history)+1)
    plt.figure(figsize=(8, 6))
    plt.plot(a,wcss_history,'o-',markersize=8)
    plt.axvline(x=k, color='r',linestyle='--',label=f'Optimal K={k}')
    plt.title('Elbow Method: WCSS vs K')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('WCSS')
    plt.legend()
    plt.grid(True)
    plt.show()
    
class KNN:
    def __init__(self,k=5):
        self.k=k
        self.X_train=None
        self.y_train=None
    def fit(self,X,y):
        self.X_train=X
        self.y_train=y
    def predict(self,X_test):
        f=np.sum((self.X_train[np.newaxis,:,:]-X_test[:,np.newaxis,:])**2,axis=2)
        a=np.argsort(f,axis=1)
        a=a[:,0:self.k]
        b=self.y_train[a]
        c=np.apply_along_axis(zs,axis=1,arr=b)
        return c

class DecisionStump:
    def __init__(self):
        self.threshold=None
    def fit(self,X,y):
        maxn=0
        tt=0
        y1=np.where(y==0,0,1)
        f=X[:,5]
        a=np.unique(f)
        for t in a:
            b=np.where(f>=t,1,0)
            x=np.mean(y1==b)
            if x>maxn:
                maxn=x
                tt=t
        self.threshold=tt
    def predict(self,X):
        return np.where(X[:,5]>=self.threshold,1,0)

def preprocess_data(df,stats=None):
    df=df.copy()
    feature_cols=['u','g','r','i','z','redshift']
    df.loc[df['class']=='STAR','class']=0
    df.loc[df['class']=='GALAXY','class']=1
    df.loc[df['class']=='QSO','class']=2
    if stats==None:
        stats={}
        for c in feature_cols:
            stats[c]={'min':np.min(df[c]),'max':np.max(df[c])}
    for c in feature_cols:
        maxn=stats[c]['max']
        minn=stats[c]['min']
        if maxn==minn:
            df[c]=0
        else:
            df[c]=(df[c]-minn)/(maxn-minn)
    return df[feature_cols].values,df['class'].values,stats
def plot_redshift_distribution(df):
    a=['STAR','GALAXY','QSO']
    b=np.linspace(0,df['redshift'].max(),50)
    for i in a:
        d=df[df['class']==i]['redshift']
        plt.hist(d,bins=b,alpha=0.5,label=i,log=True)
    plt.title('Redshift Distribution by Class (Log Scale)')
    plt.xlabel('Redshift')
    plt.ylabel('Density (Log Scale)')
    plt.legend()
    plt.show()

def main():
    dummy_data=pd.DataFrame({'u': [10.0, 20.0, 10.0], 'g': [10.0, 20.0, 10.0], 'r': [10.0, 20.0, 10.0],'i': [10.0, 20.0, 10.0], 'z': [10.0, 20.0, 10.0], 'redshift': [0.0, 2.5, 0.0],'class': ['STAR', 'GALAXY', 'QSO']})
    X_dummy,y_dummy,stats_dummy=preprocess_data(dummy_data)
    print(f"Encoded Labels: {y_dummy}")
    if 'u' in stats_dummy:
        print(f"Stats (u): min={stats_dummy['u']['min']}, max={stats_dummy['u']['max']}")
    print(f"Normalized X (row 0): {X_dummy[0]}")
    print(f"Normalized X (row 1): {X_dummy[1]}") 
    if y_dummy[0] == 0 and y_dummy[1] == 1:
        print("[PASS] Encoding correct.")
    else:
        print("[FAIL] Encoding incorrect.")
            
    if X_dummy[0,0] == 0.0 and X_dummy[1,0] == 1.0:
        print("[PASS] Normalization correct.")
    else:
        print("[FAIL] Normalization incorrect.")     
    print("\n[Test] Plotting Redshift Distribution (Dummy Data)...")
    plot_redshift_distribution(dummy_data)
    plt.show()
    
    print("--- [Self-Check] Task 2: Decision Stump ---")
    X_stump = np.zeros((4, 6))
    X_stump[:, 5] = [0.0,0.1,0.8,0.9]
    y_stump = np.array([0,0,1,1])
    stump = DecisionStump()
    stump.fit(X_stump, y_stump)
    print(f"Optimal Threshold: {stump.threshold}")
    preds = stump.predict(X_stump)
    print(f"Predictions: {preds}")
    if np.array_equal(preds, [0, 0, 1, 1]):
        print("[PASS] Perfect classification.")
    else:
        print("[FAIL] Incorrect classification.")
    
    print("--- [Self-Check] Task 3: KNN ---")
    X_train_knn = np.array([
        [0,0], [0.1,0.1], [0,0.1],
        [5,5], [5.1,5.1], [5,5.1]
    ])
    y_train_knn = np.array([0,0,0, 1,1,1])
    X_test_knn = np.array([
        [0.05, 0.05], # Near 0
        [5.05, 5.05]  # Near 1
    ])
    knn = KNN(k=3)
    knn.fit(X_train_knn, y_train_knn)
    preds = knn.predict(X_test_knn)    
    print(f"KNN Predictions: {preds}")
    if np.array_equal(preds, [0, 1]):
        print("[PASS] KNN Predictions correct.")
    else:
        print("[FAIL] KNN Predictions incorrect.")
        
        
    print("--- [Self-Check] Task 4: K-Means with Optimal K ---")
    
    # 3 Groups (Clear separation, Equilateral Triangle Shape)
    # Group 1: (0,0)
    # Group 2: (10,0)
    # Group 3: (5, 8.66) -> Approx Equilateral Triangle to ensure K=2 is bad fit
    X_km = np.array([
        [0,0], [0.1,0], [0,0.1],
        [10,0], [10.1,0], [10,0.1],
        [5,8.7], [5.1,8.7], [5,8.8] 
    ])
    print("Testing Optimal K finding...")
    k_range_test = range(1, 6)
    opt_k, history = find_optimal_k(X_km, k_range_test)
    plot_WCSS(opt_k, history)
    plt.show() # Should display the elbow plot
    print(f"Range to test: {k_range_test}")
    print(f"Optimal K found: {opt_k}")
    if opt_k == 3:
        print("[PASS] Optimal K correctly identified as 3.")
    else:
        print(f"[FAIL] Optimal K identified as {opt_k}, expected 3.")
    # Check clustering with optimal K
    mkmeans = KMeans(k=3, seed=42) # Should use opt_k if correct, but hardcode 3 for safety check of KMeans logic itself
    clusters, _ = mkmeans.fit(X_km)
    counts = np.bincount(clusters)
    print(f"Cluster Counts with K=3: {counts}")
    if len(counts) == 3 and np.all(counts == 3):
        print("[PASS] Groups separated perfectly.")
    else:
        print("[FAIL] Groups mixed or standard failed.")
    
    print("--- [Self-Check] Task 5: Metrics ---")
    y_true_m = np.array([0, 1, 1, 2])
    y_pred_m = np.array([0, 1, 2, 2])
    classes = ['Class0', 'Class1', 'Class2']
    df = evaluate_per_class(y_true_m, y_pred_m, classes)
    print(df)
    p1 = df.loc['Class1', 'Precision']
    r1 = df.loc['Class1', 'Recall']
    if np.isclose(p1, 1.0) and np.isclose(r1, 0.5):
        print("[PASS] Metrics calculation correct.")
    else:
        print(f"[FAIL] Metrics incorrect. Got P={p1}, R={r1}")
    
if __name__=='__main__':
    main()