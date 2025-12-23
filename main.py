from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from datetime import datetime, timedelta
import ee

# --- Inicialización de GEE ---
try:
    ee.Initialize(project='awesome-tube-442917-b4')
    print("✅ Google Earth Engine inicializado correctamente.")
except Exception as e:
    print(f"❌ Error CRÍTICO al inicializar Google Earth Engine: {e}")
    raise

# --- Definición de la App y Modelos de Datos ---
app = FastAPI(
    title="API de Análisis Geoespacial con IA (GEE)",
    version="3.8.0"
)
app.mount("/static", StaticFiles(directory="static"), name="static")

class AnalysisRequest(BaseModel):
    latitude: float
    longitude: float

class TemporalAnalysisRequest(BaseModel):
    latitude: float
    longitude: float
    year_a: int = 2020 
    year_b: int = 2024 

class HistoricalRequest(BaseModel):
    latitude: float
    longitude: float
    index_name: str = "NDWI" # Puede ser "NDWI", "NDVI", etc.

# --- 🧠 CONFIGURACIÓN DEL MODELO DE IA ---
MODELO_ASSET_ID = 'users/edgarccallo2/modelo_segmentacion_titicaca'
BANDAS_SENTINEL = ['B2', 'B3', 'B4', 'B8', 'B11'] 
INDICES_AUXILIARES = ['NDVI', 'MNDWI']
FEATURES = BANDAS_SENTINEL + INDICES_AUXILIARES

# --- 🧠 LÓGICA DE ANÁLISIS (Funciones Auxiliares) ---

def add_indices(image):
    """Calcula NDVI y MNDWI para la imagen Sentinel-2."""
    ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
    mndwi = image.normalizedDifference(['B3', 'B11']).rename('MNDWI')
    return image.addBands(ndvi).addBands(mndwi)

def format_ia_report(ia_analysis):
    """Formatea el reporte de IA."""
    return {
        "agua_clasificada_km2": ia_analysis.get("water_area_sq_km", 0),
        "estado": "procesado",
        "imagen_clasificacion": ia_analysis.get('classification_url', '')
    }

def safe_float(value, default=0.0):
    """Convierte valor a float de forma segura."""
    try:
        if value is None:
            return default
        return float(value)
    except:
        return default

def get_best_image(region, start_date, end_date, cloud_threshold=20):
    """
    Obtiene la mejor imagen disponible con validación.
    Aumenta automáticamente el umbral de nubes si no encuentra imágenes.
    """
    for cloud_pct in [cloud_threshold, 30, 50, 80]:
        collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                     .filterBounds(region)
                     .filterDate(start_date, end_date)
                     .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', cloud_pct)))
        
        # Verificar si hay imágenes
        count = collection.size().getInfo()
        print(f"   📊 Imágenes encontradas con <{cloud_pct}% nubes: {count}")
        
        if count > 0:
            # Si hay suficientes imágenes, usar median
            if count >= 3:
                print(f"   ✅ Usando median() con {count} imágenes")
                return collection.median()
            # Si hay pocas, usar mosaic
            else:
                print(f"   ✅ Usando mosaic() con {count} imágenes")
                return collection.mosaic()
    
    # Si no encuentra nada, lanzar error
    raise ValueError("No se encontraron imágenes Sentinel-2 para esta ubicación y fechas")

def analyze_full_dashboard(latitude: float, longitude: float) -> dict:
    """Función V3.8.0 para el dashboard estadístico - CORREGIDA."""
    point = ee.Geometry.Point([longitude, latitude])
    region = point.buffer(5000).bounds() 
    
    print(f"📊 Analizando región de 5km alrededor del punto...")
    
    # ========== PASO 1: CARGAR Y PROCESAR SENTINEL-2 ==========
    today = datetime.now()
    end_date = today.strftime('%Y-%m-%d')
    start_date = (today - timedelta(days=90)).strftime('%Y-%m-%d')
    
    print(f"📅 Buscando imágenes entre {start_date} y {end_date}")
    
    try:
        s2_image = get_best_image(region, start_date, end_date)
    except ValueError:
        print("⚠️  No se encontraron imágenes recientes, ampliando búsqueda a 6 meses...")
        start_date = (today - timedelta(days=180)).strftime('%Y-%m-%d')
        s2_image = get_best_image(region, start_date, end_date)
    
    # Calcular índices vegetación
    ndvi = s2_image.normalizedDifference(['B8', 'B4']).rename('ndvi')
    ndwi_gao = s2_image.normalizedDifference(['B8', 'B12']).rename('ndwi_gao')
    
    # ========== PASO 2: CARGAR PRECIPITACIÓN (CHIRPS) ==========
    rainfall = (ee.ImageCollection('UCSB-CHG/CHIRPS/PENTAD')
                .filterBounds(region)
                .filterDate(start_date, end_date)
                .mean()
                .rename('rainfall'))
    
    # ========== PASO 3: CARGAR TEMPERATURA (LANDSAT 9) ==========
    temp_data = (ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
                 .filterBounds(region)
                 .filterDate(start_date, end_date)
                 .map(lambda img: img.multiply(0.00341802).add(149.0))
                 .select(['ST_B10'])
                 .mean()
                 .rename('temp_land'))
    
    # ========== PASO 4: CARGAR EVAPOTRANSPIRACIÓN (MODIS) ==========
    evapotranspiration = (ee.ImageCollection('MODIS/061/MOD16A2')
                          .filterBounds(region)
                          .filterDate(start_date, end_date)
                          .sort('system:time_start', False).first())
    
    et = ee.Image(ee.Algorithms.If(
        evapotranspiration, 
        evapotranspiration.select('ET'), 
        ee.Image(0).rename('ET')
    ))
    
    # ========== PASO 5: CLASIFICACIÓN DE AGUA (IA) ==========
    image_with_features = add_indices(s2_image.clip(region).select(BANDAS_SENTINEL))
    classifier = ee.Classifier.load(MODELO_ASSET_ID)
    classified_image = image_with_features.select(FEATURES).classify(classifier)
    water_mask = classified_image.eq(1).rename('agua_ia')
    
    # ========== PASO 6: CALCULAR ESTADÍSTICAS ==========
    bands_for_mean = ee.Image.cat([ndvi, ndwi_gao, rainfall, temp_data, et])
    
    stats_mean = bands_for_mean.reduceRegion(
        reducer=ee.Reducer.mean(), 
        geometry=region, 
        scale=30, 
        maxPixels=1e9
    ).getInfo()
    
    # Calcular área de agua
    area_image = water_mask.multiply(ee.Image.pixelArea()).rename('area_agua_m2')
    stats_sum = area_image.reduceRegion(
        reducer=ee.Reducer.sum(), 
        geometry=region, 
        scale=10, 
        maxPixels=1e9
    ).getInfo()
    
    area_km2 = safe_float(stats_sum.get('area_agua_m2', 0)) / 1e6
    region_area_km2 = region.area(maxError=1).getInfo() / 1e6
    
    # Generar URL de clasificación
    classification_url = classified_image.visualize(
        palette=['00000000', '0000FF'], min=0, max=1
    ).getThumbURL({'region': region, 'dimensions': '512x512', 'format': 'png'})

    return {
        "reporte_indices": {
            "ndvi_promedio": round(safe_float(stats_mean.get('ndvi', 0)), 4), 
            "ndwi_gao_promedio": round(safe_float(stats_mean.get('ndwi_gao', 0)), 4)
        },
        "reporte_hidrologico": {
            "precipitacion_promedio_mm": round(safe_float(stats_mean.get('rainfall', 0)), 2), 
            "temperatura_tierra_k": round(safe_float(stats_mean.get('temp_land', 0)), 2),
            "evapotranspiracion_et_kg_m2_8d": round(safe_float(stats_mean.get('ET', 0)), 2)
        },
        "reporte_ia": {
            "area_agua_clasificada_km2": round(area_km2, 4), 
            "porcentaje_agua_region": round((area_km2 / region_area_km2) * 100 if region_area_km2 > 0 else 0, 2)
        },
        "classification_url": classification_url 
    }

# --- ⏳ LÓGICA DEL ANÁLISIS TEMPORAL (V3.8.0) ---

def get_statistics_for_year(region: ee.Geometry, year: int) -> dict:
    """Calcula NDVI y área de agua para un año específico - VERSIÓN MEJORADA."""
    start_date = f'{year}-05-01' 
    end_date = f'{year}-10-31'   
    
    try:
        print(f"   🔍 Buscando imágenes para {year}...")
        
        # Intentar con diferentes umbrales de nubes
        s2_image = get_best_image(region, start_date, end_date, cloud_threshold=20)
        
        ndvi = s2_image.normalizedDifference(['B8', 'B4']).rename('ndvi')
        
        image_with_features = add_indices(s2_image.clip(region).select(BANDAS_SENTINEL))
        classifier = ee.Classifier.load(MODELO_ASSET_ID)
        classified_image = image_with_features.select(FEATURES).classify(classifier)
        water_mask = classified_image.eq(1).rename('agua_ia')
        
        area_image = water_mask.multiply(ee.Image.pixelArea()).rename('area_agua_m2')
        
        # Calcular por separado
        ndvi_stats = ndvi.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region, 
            scale=30, 
            maxPixels=1e9
        ).getInfo()
        
        area_stats = area_image.reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=region, 
            scale=30, 
            maxPixels=1e9
        ).getInfo()
        
        ndvi_mean = safe_float(ndvi_stats.get('ndvi', 0))
        area_m2 = safe_float(area_stats.get('area_agua_m2', 0))
        area_km2 = area_m2 / 1e6
        
        print(f"   ✅ Año {year}: NDVI={ndvi_mean:.4f}, Área={area_km2:.4f} km²")
        
        return {
            'ndvi_promedio': ndvi_mean,
            'area_agua_km2': area_km2
        }
    except Exception as e:
        print(f"   ❌ Error procesando año {year}: {str(e)}")
        return {
            'ndvi_promedio': 0.0,
            'area_agua_km2': 0.0
        }

def analyze_temporal_change(latitude: float, longitude: float, year_a: int, year_b: int) -> dict:
    """Compara estadísticas entre dos años - VERSION MEJORADA."""
    point = ee.Geometry.Point([longitude, latitude])
    region = point.buffer(5000).bounds() 
    
    print("⏳ Ejecutando análisis temporal...")
    print(f"   Procesando año {year_a}...")
    stats_a = get_statistics_for_year(region, year_a)
    
    print(f"   Procesando año {year_b}...")
    stats_b = get_statistics_for_year(region, year_b)
    
    print("✅ Análisis temporal completado.")
    
    # Los valores ya son floats
    area_a = stats_a['area_agua_km2']
    area_b = stats_b['area_agua_km2']
    
    ndvi_a = stats_a['ndvi_promedio']
    ndvi_b = stats_b['ndvi_promedio']
    
    region_area_km2 = region.area(maxError=1).getInfo() / 1e6
    
    # Calcular cambios
    cambio_km2 = round(area_b - area_a, 4)
    cambio_porcentual = round(((area_b - area_a) / area_a * 100) if area_a > 0 else 0, 2)
    cambio_ndvi = round(ndvi_b - ndvi_a, 4)
    
    return {
        "region_analizada_km2": round(region_area_km2, 4),
        "comparacion_agua_ia": {
            f"area_{year_a}_km2": round(area_a, 4),
            f"area_{year_b}_km2": round(area_b, 4),
            "cambio_km2": cambio_km2,
            "cambio_porcentual": cambio_porcentual
        },
        "comparacion_vegetacion_ndvi": {
            f"ndvi_{year_a}": round(ndvi_a, 4),
            f"ndvi_{year_b}": round(ndvi_b, 4),
            "cambio_ndvi": cambio_ndvi
        }
    }
# --- ⏳ LÓGICA DE SERIE DE TIEMPO HISTÓRICA COMPLETA (1984-Hoy) ---

# Nombres de bandas comunes a los que vamos a renombrar todo
BANDS_HARMONIZED = ['blue', 'green', 'red', 'nir', 'swir1', 'qa_pixel']
BANDS_LANDSAT_5_7 = ['B1', 'B2', 'B3', 'B4', 'B5', 'QA_PIXEL']
BANDS_LANDSAT_8_9 = ['B2', 'B3', 'B4', 'B5', 'B6', 'QA_PIXEL']
BANDS_SENTINEL_2 = ['B2', 'B3', 'B4', 'B8', 'B11', 'QA_PIXEL'] # Usamos B8 para NIR

# --- Funciones de Enmascaramiento de Nubes (una para cada familia) ---

def maskL457(image):
    qa = image.select('qa_pixel')
    # Bits 3 (sombra) y 5 (nube) deben ser 0
    cloudShadowBitMask = (1 << 3)
    cloudsBitMask = (1 << 5)
    mask = qa.bitwiseAnd(cloudShadowBitMask).eq(0) \
             .And(qa.bitwiseAnd(cloudsBitMask).eq(0))
    return image.updateMask(mask)

def maskL89(image):
    qa = image.select('qa_pixel')
    # Bits 3 (sombra) y 4 (nube) deben ser 0
    cloudShadowBitMask = (1 << 3)
    cloudsBitMask = (1 << 4)
    mask = qa.bitwiseAnd(cloudShadowBitMask).eq(0) \
             .And(qa.bitwiseAnd(cloudsBitMask).eq(0))
    return image.updateMask(mask)

def maskS2(image):
    qa = image.select('qa_pixel')
    # Bits 10 (nube) y 11 (cirrus) deben ser 0
    cloudBitMask = 1 << 10
    cirrusBitMask = 1 << 11
    mask = qa.bitwiseAnd(cloudBitMask).eq(0) \
             .And(qa.bitwiseAnd(cirrusBitMask).eq(0))
    return image.updateMask(mask)

# --- Función principal de Armonización y Cálculo de Índices ---

def prepare_historical_collection(point, index_name="NDWI"):
    
    def add_index(image):
        if index_name == "NDVI":
            # NDVI = (NIR - Red) / (NIR + Red)
            idx = image.normalizedDifference(['nir', 'red']).rename('index_value')
        elif index_name == "MNDWI":
            # MNDWI = (Green - SWIR1) / (Green + SWIR1)
            idx = image.normalizedDifference(['green', 'swir1']).rename('index_value')
        else: # Por defecto, NDWI (McFeeters)
            # NDWI = (Green - NIR) / (Green + NIR)
            idx = image.normalizedDifference(['green', 'nir']).rename('index_value')
        return image.addBands(idx)

    # 1. LANDSAT 9 (2021-Hoy)
    l9 = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2') \
           .filterBounds(point) \
           .select(BANDS_LANDSAT_8_9, BANDS_HARMONIZED) \
           .map(maskL89)

    # 2. LANDSAT 8 (2013-Hoy)
    l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2') \
           .filterBounds(point) \
           .select(BANDS_LANDSAT_8_9, BANDS_HARMONIZED) \
           .map(maskL89)

    # 3. LANDSAT 7 (1999-Hoy, con fallas desde 2003 pero útil)
    l7 = ee.ImageCollection('LANDSAT/LE07/C02/T1_L2') \
           .filterBounds(point) \
           .select(BANDS_LANDSAT_5_7, BANDS_HARMONIZED) \
           .map(maskL457)

    # 4. LANDSAT 5 (1984-2012)
    l5 = ee.ImageCollection('LANDSAT/LT05/C02/T1_L2') \
           .filterBounds(point) \
           .select(BANDS_LANDSAT_5_7, BANDS_HARMONIZED) \
           .map(maskL457)

    # 5. SENTINEL-2 (2015-Hoy)
    # Nota: Usamos la colección S2_SR_HARMONIZED para compatibilidad con Landsat
    s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
           .filterBounds(point) \
           .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80)) \
           .select(BANDS_SENTINEL_2, BANDS_HARMONIZED) \
           .map(maskS2)

    # 6. Unir todas las colecciones
    full_collection = ee.ImageCollection(l5.merge(l7).merge(l8).merge(l9).merge(s2)) \
                        .sort('system:time_start')
    
    # 7. Aplicar el cálculo de índice a toda la colección
    return full_collection.map(add_index)

# --- Función de Extracción de Datos para la Serie de Tiempo ---

def get_timeseries_at_point(collection, point):
    
    def extract_value(image):
        # Muestrea la imagen en el punto. 'scale' 30m es estándar para Landsat.
        data = image.select('index_value').sample(region=point, scale=30, numPixels=1)
        
        # Si el muestreo tiene datos, devuelve una feature con la fecha y el valor
        return ee.Feature(None, {
            'time': image.get('system:time_start'),
            'value': data.first().get('index_value')
        }).set('isEmpty', data.size().eq(0)) # Marcar si está vacío

    # Mapear la función de extracción
    timeseries = collection.map(extract_value)
    
    # Filtrar resultados nulos (donde no había píxeles, ej. borde de imagen)
    timeseries = timeseries.filter(ee.Filter.eq('isEmpty', 0))
    
    # .getInfo() trae los datos del servidor de GEE a nuestro script de FastAPI
    # ⚠️ Esto es rápido para un punto, pero NUNCA lo harías para un área grande
    return timeseries.getInfo()

# --- ENDPOINTS DE LA API (V3.8.0) ---

@app.get("/")
async def read_root():
    return FileResponse('static/index.html')

@app.post("/get_image/")
async def get_image_url(request: AnalysisRequest):
    """Devuelve la URL de la imagen satelital (RGB) - VERSIÓN CORREGIDA."""
    try:
        print(f"\n{'='*60}")
        print(f"🛰️  OBTENIENDO IMAGEN SATELITAL")
        print(f"📍 Coordenadas: ({request.latitude}, {request.longitude})")
        
        point = ee.Geometry.Point([request.longitude, request.latitude])
        region = point.buffer(5000).bounds()
        
        # Intentar primero con fechas recientes (últimos 3 meses)
        today = datetime.now()
        end_date = today.strftime('%Y-%m-%d')
        start_date = (today - timedelta(days=90)).strftime('%Y-%m-%d')
        
        print(f"📅 Buscando imágenes entre {start_date} y {end_date}")
        
        try:
            image = get_best_image(region, start_date, end_date)
        except ValueError:
            # Si no hay imágenes recientes, ampliar a 1 año
            print("⚠️  No se encontraron imágenes recientes, ampliando búsqueda a 1 año...")
            start_date = (today - timedelta(days=365)).strftime('%Y-%m-%d')
            image = get_best_image(region, start_date, end_date)
        
        # Parámetros de visualización mejorados
        vis_params = {
            'bands': ['B4', 'B3', 'B2'], 
            'min': 0, 
            'max': 3000, 
            'gamma': 1.4
        }
        
        url_string = image.visualize(**vis_params).getThumbURL({
            'region': region, 
            'dimensions': '512x512', 
            'format': 'png'
        })
        
        print(f"✅ URL generada exitosamente")
        print(f"{'='*60}\n")
        
        return {"imageUrl": url_string}
        
    except Exception as e:
        print(f"❌ ERROR obteniendo imagen: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500, 
            detail=f"Error obteniendo imagen: {str(e)}"
        )

@app.post("/analyze_lake_ia/")
async def analyze_location_with_ia(request: AnalysisRequest):
    """Realiza segmentación de agua con IA."""
    try:
        point = ee.Geometry.Point([request.longitude, request.latitude])
        region = point.buffer(5000).bounds() 
        
        # Usar la misma lógica mejorada para obtener imágenes
        today = datetime.now()
        end_date = today.strftime('%Y-%m-%d')
        start_date = (today - timedelta(days=90)).strftime('%Y-%m-%d')
        
        try:
            image_collection = get_best_image(region, start_date, end_date)
        except ValueError:
            start_date = (today - timedelta(days=180)).strftime('%Y-%m-%d')
            image_collection = get_best_image(region, start_date, end_date)
        
        image_base = image_collection.clip(region).select(BANDAS_SENTINEL)
        image_with_features = add_indices(image_base)
        classifier = ee.Classifier.load(MODELO_ASSET_ID)
        classified_image = image_with_features.select(FEATURES).classify(classifier)
        
        water_mask = classified_image.eq(1)
        
        result_dict = water_mask.multiply(ee.Image.pixelArea()).reduceRegion(
            reducer=ee.Reducer.sum(), geometry=region, scale=10, maxPixels=1e9
        ).getInfo()
        
        water_area_sq_m = list(result_dict.values())[0] if result_dict else 0
        
        classification_url = classified_image.visualize(
            palette=['00000000', '0000FF'], min=0, max=1
        ).getThumbURL({'region': region, 'dimensions': '512x512', 'format': 'png'})
        
        ia_analysis = {
            "water_area_sq_km": water_area_sq_m / 1e6 if water_area_sq_m else 0,
            "classification_url": classification_url
        }
        
        formatted_report = format_ia_report(ia_analysis)
        return {
            "location": {"lat": request.latitude, "lon": request.longitude},
            "report": formatted_report,
            "classification_image_url": ia_analysis.get('classification_url')
        }
    except Exception as e:
        print(f"❌ ERROR en análisis de IA: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error en análisis de IA: {str(e)}")

@app.post("/analyze_dashboard/")
async def analyze_dashboard_endpoint(request: AnalysisRequest):
    """(V3.8.0) Devuelve reporte estadístico completo."""
    try:
        print(f"\n{'='*60}")
        print(f"🚀 INICIANDO ANÁLISIS DE DASHBOARD ESTADÍSTICO")
        print(f"{'='*60}")
        
        dashboard_data = analyze_full_dashboard(request.latitude, request.longitude)
        
        print(f"✅ Dashboard generado exitosamente")
        print(f"{'='*60}\n")
        
        return {
            "location": {"lat": request.latitude, "lon": request.longitude},
            "dashboard_report": dashboard_data
        }
    except Exception as e:
        print(f"❌ ERROR en Dashboard: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error en Dashboard: {str(e)}")

@app.post("/analyze_temporal_change/")
async def analyze_temporal_endpoint(request: TemporalAnalysisRequest):
    """(V3.8.0) Compara estadísticas de agua (IA) y NDVI entre dos años."""
    try:
        print(f"\n{'='*60}")
        print(f"🚀 INICIANDO ANÁLISIS TEMPORAL")
        print(f"📍 Ubicación: ({request.latitude}, {request.longitude})")
        print(f"Comparando {request.year_a} vs {request.year_b}")
        print(f"{'='*60}")
        
        temporal_data = analyze_temporal_change(
            request.latitude, request.longitude, request.year_a, request.year_b
        )
        
        print(f"✅ Análisis temporal completado exitosamente")
        print(f"{'='*60}\n")
        
        return {
            "location": {"lat": request.latitude, "lon": request.longitude},
            "temporal_report": temporal_data
        }
    except Exception as e:
        print(f"❌ ERROR en análisis Temporal: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error en análisis Temporal: {str(e)}")

@app.post("/get_temporal_images/")
async def get_temporal_images(request: TemporalAnalysisRequest):
    """(V3.8.0) Retorna imágenes satelitales RGB de dos años - VERSIÓN MEJORADA."""
    try:
        print(f"\n{'='*60}")
        print(f"🛰️  GENERANDO IMÁGENES TEMPORALES")
        print(f"Años: {request.year_a} vs {request.year_b}")
        print(f"{'='*60}")
        
        point = ee.Geometry.Point([request.longitude, request.latitude])
        region = point.buffer(5000).bounds()
        
        # ========== IMAGEN AÑO A ==========
        start_date_a = f'{request.year_a}-05-01'
        end_date_a = f'{request.year_a}-10-31'
        
        print(f"\n📅 Procesando año {request.year_a}...")
        image_a = get_best_image(region, start_date_a, end_date_a, cloud_threshold=20)
        
        vis_params = {'bands': ['B4', 'B3', 'B2'], 'min': 0, 'max': 3000, 'gamma': 1.4}
        url_image_a = image_a.visualize(**vis_params).getThumbURL({
            'region': region, 'dimensions': '512x512', 'format': 'png'
        })
        
        # ========== IMAGEN AÑO B ==========
        start_date_b = f'{request.year_b}-05-01'
        end_date_b = f'{request.year_b}-10-31'
        
        print(f"📅 Procesando año {request.year_b}...")
        image_b = get_best_image(region, start_date_b, end_date_b, cloud_threshold=20)
        
        url_image_b = image_b.visualize(**vis_params).getThumbURL({
            'region': region, 'dimensions': '512x512', 'format': 'png'
        })
        
        # ========== ÍNDICE NDVI AÑO A ==========
        ndvi_a = image_a.normalizedDifference(['B8', 'B4']).rename('ndvi')
        url_ndvi_a = ndvi_a.visualize(min=-1, max=1, palette=['red', 'yellow', 'green']).getThumbURL({
            'region': region, 'dimensions': '512x512', 'format': 'png'
        })
        
        # ========== ÍNDICE NDVI AÑO B ==========
        ndvi_b = image_b.normalizedDifference(['B8', 'B4']).rename('ndvi')
        url_ndvi_b = ndvi_b.visualize(min=-1, max=1, palette=['red', 'yellow', 'green']).getThumbURL({
            'region': region, 'dimensions': '512x512', 'format': 'png'
        })
        
        # ========== CLASIFICACIÓN DE AGUA (IA) AÑO A ==========
        image_with_features_a = add_indices(image_a.clip(region).select(BANDAS_SENTINEL))
        classifier = ee.Classifier.load(MODELO_ASSET_ID)
        classified_a = image_with_features_a.select(FEATURES).classify(classifier)
        url_water_a = classified_a.visualize(
            palette=['00000000', '0000FF'], min=0, max=1
        ).getThumbURL({'region': region, 'dimensions': '512x512', 'format': 'png'})
        
        # ========== CLASIFICACIÓN DE AGUA (IA) AÑO B ==========
        image_with_features_b = add_indices(image_b.clip(region).select(BANDAS_SENTINEL))
        classified_b = image_with_features_b.select(FEATURES).classify(classifier)
        url_water_b = classified_b.visualize(
            palette=['00000000', '0000FF'], min=0, max=1
        ).getThumbURL({'region': region, 'dimensions': '512x512', 'format': 'png'})
        
        print(f"✅ Imágenes generadas exitosamente")
        print(f"{'='*60}\n")
        
        return {
            "location": {"lat": request.latitude, "lon": request.longitude},
            "imagenes_temporales": {
                f"año_{request.year_a}": {
                    "rgb": url_image_a,
                    "ndvi": url_ndvi_a,
                    "clasificacion_agua_ia": url_water_a
                },
                f"año_{request.year_b}": {
                    "rgb": url_image_b,
                    "ndvi": url_ndvi_b,
                    "clasificacion_agua_ia": url_water_b
                }
            },
            "instrucciones": {
                "rgb": "Imagen natural (RGB) - permite ver cambios visuales",
                "ndvi": "Índice de vegetación - verde=vegetación, rojo=sin vegetación",
                "clasificacion_agua_ia": "Azul=agua detectada por IA, Negro=no agua"
            }
        }
    except Exception as e:
        print(f"❌ ERROR generando imágenes temporales: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error generando imágenes: {str(e)}")

@app.post("/get_historical_timeseries/")
async def get_historical_timeseries_endpoint(request: HistoricalRequest):
    # ⬇️ CORRECCIÓN 2: Este 'try' debe estar en el Nivel 1 (con 4 espacios)
    try:
        print(f"\n{'='*60}")
        print(f"📊 INICIANDO ANÁLISIS DE SERIE DE TIEMPO HISTÓRICA")
        print(f"📍 Punto: ({request.latitude}, {request.longitude})")
        print(f"📈 Índice: {request.index_name}")
        print(f"{'='*60}")

        point = ee.Geometry.Point([request.longitude, request.latitude])

        # 1. Preparar la colección armonizada (1984-Hoy)
        print(" Preparando colecciones (Landsat 5,7,8,9 + Sentinel-2)...")
        historical_collection = prepare_historical_collection(point, request.index_name)

         # 2. Extraer la serie de tiempo (esto ejecuta el cómputo en GEE)
        print("   Extrayendo valores en el punto (puede tardar unos segundos)...")
        timeseries_data = get_timeseries_at_point(historical_collection, point)

        # 3. Formatear la salida para el frontend (para Chart.js, etc.)
        print("   Formateando resultados...")
        results = []
        for feature in timeseries_data['features']:
             props = feature['properties']
            # Convertir milisegundos a una fecha ISO (ej: "2023-10-27")
        date_str = datetime.utcfromtimestamp(props['time'] / 1000).strftime('%Y-%m-%d')
        results.append({
             'date': date_str,
             'value': round(props['value'], 4) if props['value'] is not None else None
             })

        print(f"✅ Serie de tiempo generada. {len(results)} puntos encontrados.")
        print(f"{'='*60}\n")

        return {
            "location": {"lat": request.latitude, "lon": request.longitude},
            "index_name": request.index_name,
            "timeseries": results
        }

    except ee.EEException as e:
        print(f"❌ ERROR de Google Earth Engine: {e}")
        raise HTTPException(status_code=500, detail=f"Error de GEE: {str(e)}")
    except Exception as e:
        print(f"❌ ERROR en la serie de tiempo: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error interno: {str(e)}")