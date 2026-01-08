# Urban Heat Island Mitigation and Energy Optimization

Urban Heat Island (UHI) effect refers to the phenomenon where urban areas experience higher temperatures than surrounding rural regions due to factors such as dense buildings, reduced vegetation, paved surfaces, and human activities. This increase in temperature leads to higher energy consumption, environmental stress, and reduced urban comfort.

This project focuses on analyzing and predicting Urban Heat Island effects and supporting energy optimization using satellite remote sensing data and machine learning techniques.

The dataset used in this project is obtained from Sentinel-2 and MODIS satellites through Google Earth Engine (GEE). Sentinel-2 data provides high-resolution multispectral information that is useful for land use, land cover, and vegetation analysis. MODIS data is used to extract Land Surface Temperature (LST) and study thermal patterns over urban areas.

Machine learning is applied using the Random Forest algorithm to model the relationship between satellite-derived features and urban heat intensity. Random Forest is chosen due to its ability to handle complex and non-linear relationships, its robustness to overfitting, and its strong performance with environmental and geospatial data.

The trained model helps identify high-heat zones, understand the influence of vegetation and built-up areas, and support decision-making for urban heat mitigation and energy optimization strategies.

To make the system interactive and user-friendly, the machine learning model is deployed using a Flask web application. The web interface allows users to input parameters and view prediction results, making the project suitable for practical use and demonstration.

Technologies Used:
- Google Earth Engine (GEE)
- Sentinel-2 satellite data
- MODIS satellite data
- Random Forest Machine Learning algorithm
- Flask web framework
- Python
- Pandas, NumPy, Scikit-learn

Applications:
- Urban Heat Island analysis
- Sustainable urban planning
- Energy optimization
- Climate-resilient city development

This project demonstrates the use of satellite data, machine learning, and web technologies to address real-world urban environmental challenges.
