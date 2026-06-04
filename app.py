from flask import Flask, render_template, request, send_from_directory
import os
import glob

app = Flask(__name__)

IMAGE_DIR = os.path.join('static', 'images')


import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('concat_Cleaned.csv')

def function_cluster(name,k):
    
   
    new_df = df[df['city'] ==name]
    
    features = ['temperature', 'humidity', 'windSpeed', 'demand', 'pressure']

    X_scaled = new_df[features]

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans_labels = kmeans.fit_predict(X_scaled)

    

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=kmeans_labels, palette='Set1')
    plt.title("KMeans Clusters (PCA reduced)")
    # plt.show()
    
    plt.savefig('static/images/cluster.png')

    
    new_df['cluster'] = kmeans_labels

    cluster_summary = new_df.groupby('cluster')[features].mean()
    
    

    

    # Define distinct colors for each feature
    colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#CC99FF']  # Adjust as needed

    # Create subplots
    fig, axs = plt.subplots(nrows=1, ncols=len(features), figsize=(20, 5), constrained_layout=True)

    # Plot each feature in a separate subplot with a distinct color
    for i, feature in enumerate(features):
        sns.barplot(ax=axs[i], x=cluster_summary.index, y=cluster_summary[feature], color=colors[i])
        axs[i].set_title(f'Avg {feature} per Cluster')
        axs[i].set_xlabel('Cluster')
        axs[i].set_ylabel(feature)

    # Show the combined plot
    plt.suptitle('Cluster-wise Average Feature Values', fontsize=16, y=1.05)
    # plt.show()
    
    plt.savefig('static/images/cluster_detail.png')


import joblib


scaler = joblib.load('models/y_scaler.pkl')

elastic_net =  joblib.load('models/elastic_net.pkl')
rf  =joblib.load('models/rf.pkl')
tuned_Rf = joblib.load('models/tuned_Rf.pkl')
tuned_xgb = joblib.load('models/tuned_xgb.pkl')
xgb = joblib.load('models/xgb.pkl')


arima_dallas = joblib.load('models/arima_dallas.pkl')
arima_houston = joblib.load('models/arima_houston.pkl')
arima_la = joblib.load('models/arima_la.pkl')
arima_nyc = joblib.load('models/arima_nyc.pkl')
arima_philadelphia = joblib.load('models/arima_philadelphia.pkl')
arima_phoenix = joblib.load('models/arima_phoenix.pkl')
arima_sanAntonio = joblib.load('models/arima_sanAntonio.pkl')
arima_sanDiego = joblib.load('models/arima_sanDiego.pkl')
arima_sanJose = joblib.load('models/arima_sanJose.pkl')
arima_seattle = joblib.load('models/arima_seattle.pkl')

model_Diction = {
    'elastic_net' : elastic_net,
    'rf':rf,
    'tuned_Rf':tuned_Rf,
    'tuned_xgb':tuned_xgb,
    'xgb':xgb
}

arima_models_diction = {
    "houston" : arima_houston,
    "la" : arima_la,
    "nyc":arima_nyc,
    "philadelphia":arima_philadelphia,
    "phoenix":arima_phoenix,
    "san antonio":arima_sanAntonio,
    "san diego":arima_sanDiego,
    "san jose":arima_sanJose,
    "seattle":arima_seattle,
    "dallas":arima_dallas
}


def make_predictions(city, range1, range2,model_name):

    model = model_Diction[model_name]
    
    df = pd.read_csv('model_data.csv')
    df['time'] = pd.to_datetime(df['time'])
    df_forcast = pd.read_csv('forcasting_data.csv')
    df_forcast['time'] = pd.to_datetime(df_forcast['time'])
    
  
    new_df = df[df['city'] == city]
    range1 = pd.to_datetime(range1)
    range2 = pd.to_datetime(range2)
    
    forcast_time = new_df[(new_df['time'] >= range1) & (new_df['time'] <= range2)]['time']
    demands_true = new_df[(new_df['time'] >= range1) & (new_df['time'] <= range2)]['demand']
    
    
    df_forcast = df_forcast[df_forcast['city'] == city]
    df_forcast = df_forcast[(df_forcast['time'] >= range1) & (df_forcast['time'] <= range2)]
    df_forcast.drop(['time', 'city'], axis=1, inplace=True)
    

    y_pred = model.predict(df_forcast)
    
   
    y_pred = scaler.inverse_transform(y_pred.reshape(-1, 1))
    

    plt.figure(figsize=(10, 6))
    
    plt.plot(forcast_time, demands_true, label='True Demand', color='blue', marker='o')
    plt.plot(forcast_time, y_pred, label='Predicted Demand', color='red', linestyle='--', marker='x')
    
    
    plt.xlabel('Time')
    plt.ylabel('Demand')
    plt.title(f'Demand Forecasting for {city} from {range1} to {range2} with the model {model_name}')
    plt.legend()
    
   
    plt.xticks(rotation=45)
    plt.tight_layout()
    # plt.show()
    plt.savefig('static/images/forcast.png')

    

# Function to delete existing images
def delete_images():
    files = glob.glob(os.path.join(IMAGE_DIR, '*.png'))
    for f in files:
        os.remove(f)

# Delete images when server starts
delete_images()


def make_Arima_predictions(city,time):
    model = arima_models_diction[city]
    

   
    sns.set(style="whitegrid")

    
    forecast = model.forecast(time)
    forecast.index = range(1, len(forecast) + 1)

    
    plt.figure(figsize=(12, 6))
    plt.plot(
        forecast.index, 
        forecast.values, 
        marker='o', 
        linestyle='-', 
        linewidth=2, 
        color='#1f77b4', 
        markerfacecolor='white',
        markeredgewidth=2
    )

    
    plt.title(f"Next {time}-Hour Electricity Demand Forecast for {city}", fontsize=16, fontweight='bold', color="#333")
    plt.xlabel("Hour", fontsize=12)
    plt.ylabel("Predicted Demand", fontsize=12)
    plt.xticks(range(1, 25), fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True, linestyle='--', linewidth=0.5)
    plt.tight_layout()

   
    plt.savefig('static/images/forcastingImage.png')


@app.route('/')
def index():
    return render_template('index.html')  # Make sure your updated HTML is saved as templates/index.html

@app.route('/update', methods=['POST'])
def update():
    # Delete existing images
    delete_images()

    # Get user selections from the request
    city = request.form.get('city')
    clusters = request.form.get('clusters')
    model = request.form.get('model')
    start = request.form.get('start')
    print(start,type(start))
    
    end = request.form.get('end')
    forcast_time = int(request.form.get('forcast_time'))
    
    

    function_cluster(city,int(clusters))
    make_predictions(city,start,end,model)
    make_Arima_predictions(city,forcast_time)
    
    
    
    cluster_img = f"cluster.png"
    explanation_img = f"cluster_detail.png"
    prediction_img = f"forcast.png"
    forcasting_img = "forcastingImage.png"

    # Example placeholder logic:
    # For now, you could copy dummy images or generate plots here using matplotlib/seaborn/etc.

    # Return success
    return {
        'cluster_img': os.path.join(IMAGE_DIR, cluster_img),
        'explanation_img': os.path.join(IMAGE_DIR, explanation_img),
        'prediction_img': os.path.join(IMAGE_DIR, prediction_img),
        'forcasting_img': os.path.join(IMAGE_DIR, forcasting_img)
    }

if __name__ == '__main__':
    app.run(debug=True)
