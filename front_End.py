import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# Function to update the plot based on user input
def update_plot():
    city_name = dropdown_var.get()
    num_clusters = sliding_window.get()
    
    # Clear previous plots
    for widget in root.winfo_children():
        if isinstance(widget, FigureCanvasTkAgg):
            widget.get_tk_widget().destroy()
    
    # Call the function_cluster with dynamic input
    function_cluster(city_name, num_clusters)

# Function to create and display the plots
def function_cluster(name, k):
    df = pd.read_csv('concat_Cleaned.csv')
    new_df = df[df['city'] == name]
    
    features = ['temperature', 'humidity', 'windSpeed', 'demand', 'pressure']
    
    # PCA for dimensionality reduction
    X_scaled = new_df[features]
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    # KMeans clustering
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans_labels = kmeans.fit_predict(X_scaled)
    
    # Plot the PCA-reduced data with KMeans clusters
    fig, ax = plt.subplots(figsize=(5,5))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=kmeans_labels, palette='Set1', ax=ax)
    ax.set_title(f"KMeans Clusters (PCA reduced) for {name} - {k} Clusters")
    
    # Embed the PCA plot in Tkinter
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(padx=10, pady=10)
    canvas.draw()

    new_df['cluster'] = kmeans_labels

    # Cluster summary
    cluster_summary = new_df.groupby('cluster')[features].mean()

    # Define distinct colors for each feature
    colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#CC99FF']
    
    # Create subplots for each feature
    fig, axs = plt.subplots(nrows=1, ncols=len(features), figsize=(20, 5), constrained_layout=True)
    
    # Plot each feature in a separate subplot
    for i, feature in enumerate(features):
        sns.barplot(ax=axs[i], x=cluster_summary.index, y=cluster_summary[feature], color=colors[i])
        axs[i].set_title(f'Avg {feature} per Cluster')
        axs[i].set_xlabel('Cluster')
        axs[i].set_ylabel(feature)
    
    # Embed the combined feature plot in Tkinter
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(padx=10, pady=10)
    canvas.draw()

# Create the main Tkinter window
root = tk.Tk()
root.title('City Clusters Analysis')

# Create a Frame for the input controls
frame = tk.Frame(root)
frame.pack(padx=10, pady=10)

# Create a sliding window input (number of clusters)
sliding_window_label = tk.Label(frame, text="Number of Clusters:")
sliding_window_label.grid(row=0, column=0, padx=5, pady=5)
sliding_window = tk.Scale(frame, from_=1, to=10, orient=tk.HORIZONTAL)
sliding_window.set(3)  # Default value
sliding_window.grid(row=0, column=1, padx=5, pady=5)

# Create a dropdown menu for city selection
dropdown_label = tk.Label(frame, text="Select City:")
dropdown_label.grid(row=1, column=0, padx=5, pady=5)
dropdown_var = tk.StringVar()
dropdown_var.set('phoenix')  # Default city (replace with your actual city names)
dropdown_menu = ttk.Combobox(frame, textvariable=dropdown_var, values=['phoenix', 'CityB', 'CityC'])
dropdown_menu.grid(row=1, column=1, padx=5, pady=5)

# Create a button to update the plot
update_button = tk.Button(frame, text="Update Plot", command=update_plot)
update_button.grid(row=2, column=0, columnspan=2, pady=10)

# Start the Tkinter main loop
root.mainloop()
