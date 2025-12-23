// script.js - Versión Completa y Corregida

let map;
let marker;
const resultsDiv = document.getElementById('results');

const getImageBtn = document.getElementById('getImageBtn');
const imageDisplayDiv = document.getElementById('image-display');
let lastClickedLatLng = null; // Variable para guardar la última ubicación

// ... (dentro de la función initMap, en el map.addListener)
map.addListener('click', async (e) => {
    const lat = e.latLng.lat();
    const lon = e.latLng.lng();
    
    // Guardamos la última ubicación clickeada
    lastClickedLatLng = { latitude: lat, longitude: lon };

    // Habilitamos el botón de obtener imagen
    getImageBtn.disabled = false;
    
    placeMarker(e.latLng);
    await analyzeCoordinates(lat, lon);
});

// --- AÑADE ESTE NUEVO BLOQUE DE CÓDIGO ---
// Event listener para el nuevo botón
getImageBtn.addEventListener('click', async () => {
    if (!lastClickedLatLng) {
        alert("Por favor, primero haz clic en el mapa para seleccionar una ubicación.");
        return;
    }

    imageDisplayDiv.innerHTML = '<p>Buscando la imagen más reciente en GEE...</p>';
    getImageBtn.disabled = true; // Deshabilitar mientras se procesa

    try {
        const response = await fetch('/get_image/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(lastClickedLatLng),
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || `Error del servidor: ${response.status}`);
        }

        // Mostramos la imagen
        imageDisplayDiv.innerHTML = `<a href="${data.imageUrl}" target="_blank"><img src="${data.imageUrl}" alt="Imagen satelital reciente"></a>`;

    } catch (error) {
        imageDisplayDiv.innerHTML = `<p style="color: red;">Error al obtener la imagen: ${error.message}</p>`;
    } finally {
        getImageBtn.disabled = false; // Rehabilitar el botón
    }
});

// Inicializar el mapa cuando la página cargue
function initMap() {
    // Coordenadas iniciales (Puno, Perú)
    const initialPosition = { lat: -15.8402, lng: -70.0219 };
    
    // Crear el mapa
    map = new google.maps.Map(document.getElementById('map'), {
        center: initialPosition,
        zoom: 12,
        mapTypeId: 'satellite'
    });

    // Agregar evento de clic en el mapa
    map.addListener('click', function(event) {
        const lat = event.latLng.lat();
        const lon = event.latLng.lng();
        
        // Colocar o mover el marcador
        if (marker) {
            marker.setPosition(event.latLng);
        } else {
            marker = new google.maps.Marker({
                position: event.latLng,
                map: map,
                title: 'Punto de análisis'
            });
        }
        
        // Analizar las coordenadas
        analyzeCoordinates(lat, lon);
    });
}

// Función para analizar coordenadas
async function analyzeCoordinates(lat, lon) {
    resultsDiv.innerHTML = '<p>🛰️ Analizando coordenadas con GEE: <br>Lat: ' + 
                           lat.toFixed(4) + ', Lon: ' + lon.toFixed(4) + '...</p>';
    
    const requestData = { 
        latitude: lat, 
        longitude: lon 
    };

    try {
        const response = await fetch('/analyze/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestData),
        });

        const data = await response.json();

        if (!response.ok) {
            const errorMessage = data.detail || `Error del servidor: ${response.status}`;
            throw new Error(errorMessage);
        }
        
        const report = data.report;
        resultsDiv.innerHTML = `
            <h3 style="color: ${report.color_indicador};">${report.titulo}</h3>
            <p>${report.resumen}</p>
            <p><strong>Índice:</strong> ${report.indice_calculado}</p>
            <p><strong>Valor Promedio en la Zona:</strong> ${report.valor_promedio}</p>
            <p style="margin-top: 15px; color: #666;">
                <small>📍 Coordenadas: ${lat.toFixed(4)}, ${lon.toFixed(4)}</small>
            </p>
        `;

    } catch (error) {
        resultsDiv.innerHTML = `
            <p style="color: red;">❌ Error en el análisis: ${error.message}</p>
            <p style="color: #666; font-size: 0.9em;">
                Verifica que el servidor esté en ejecución y que Google Earth Engine esté inicializado.
            </p>
        `;
        console.error('Error:', error);
    }
}

// Inicializar el mapa cuando el DOM esté listo
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initMap);
} else {
    initMap();
}