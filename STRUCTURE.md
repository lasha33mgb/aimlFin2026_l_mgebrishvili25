```
./
├── requirements.txt               # Python dependencies
├── STRUCTURE.md                   # This file
│
├── task_1/                        # CNN description & cybersecurity example
│   ├── conv_net.md                # Report: CNN theory + malware classification
│   ├── generate_visuals.py        # Training script & visualization generator
│   ├── cnn_kernel.png             # Laplacian 3x3 kernel diagram
│   ├── cnn_feature_pipeline.png   # Benign/malware samples + feature map
│   └── training_curves.png        # Accuracy & loss over epochs
│
├── task_2/                        # Transformer description & visualizations
│   ├── transformer.md             # Report: Transformer theory + cybersecurity apps
│   ├── generate_visuals.py        # Attention & positional encoding visualizer
│   ├── attention_heatmap.png      # Self-attention weight matrix
│   └── positional_encoding.png    # Sinusoidal positional encoding matrix
│
└── task_3/                        # DDoS detection via regression
    ├── ddos.md                    # Report: analysis, results, visualizations
    ├── ddos_analysis.py           # Log parser + anomaly detection + plotting
    ├── l_mgebrishvili25_76543_server.log  # Server log file (67 375 entries)
    ├── traffic_regression.png     # Time series with regression line & anomalies
    └── residual_histogram.png     # Residual distribution with 3-sigma threshold
```
