from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(
    page_title="Solar Panel Tilt Optimization Simulation (3D + AI)",
    page_icon="☀️",
    layout="wide",
)


@st.cache_resource
def train_solar_model():
    """Train a machine learning model to predict optimal solar panel tilt and output."""
    rng = np.random.default_rng(42)
    n_samples = 4000

    hour = rng.integers(0, 24, size=n_samples)
    clouds = rng.uniform(0, 100, size=n_samples)
    temp = rng.uniform(5, 45, size=n_samples)
    tilt_angle = rng.uniform(0, 90, size=n_samples)

    daylight_factor = np.where((hour >= 6) & (hour <= 18), np.sin(((hour - 6) / 12.0) * np.pi), 0.0)
    irradiance = np.clip(1000.0 * daylight_factor * (1.0 - 0.85 * (clouds / 100.0)), 0.0, 1000.0)

    solar_elevation = np.where((hour >= 6) & (hour <= 18), 75.0 * daylight_factor, 0.0)
    ideal_tilt = np.clip(90.0 - solar_elevation, 10.0, 75.0)
    angle_diff_rad = np.radians(tilt_angle - ideal_tilt)

    temp_loss = 1.0 - 0.004 * np.maximum(0.0, temp - 25.0)
    power_output = np.maximum(0.0, irradiance * 0.22 * np.cos(angle_diff_rad) * temp_loss)

    df = pd.DataFrame({
        "hour": hour,
        "clouds": clouds,
        "temp": temp,
        "tilt_angle": tilt_angle,
        "irradiance": irradiance,
    })

    model = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1)
    model.fit(df, power_output)
    return model


def fetch_weather_data(city_name: str, api_key: str):
    """Fetch live weather and local timezone data from OpenWeatherMap."""
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city_name.strip(),
        "appid": api_key.strip(),
        "units": "metric",
    }
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()

    temp = float(data["main"]["temp"])
    clouds = float(data["clouds"]["all"])
    tz_offset_sec = int(data.get("timezone", 0))

    local_dt = datetime.now(timezone.utc) + timedelta(seconds=tz_offset_sec)
    local_hour = int(local_dt.hour)
    local_time_str = local_dt.strftime("%H:%M")

    return {
        "city_resolved": data.get("name", city_name),
        "temp": temp,
        "clouds": clouds,
        "hour": local_hour,
        "local_time_str": local_time_str,
    }


def predict_optimal_angle(model, hour: int, clouds: float, temp: float, fixed_angle: float = 30.0):
    """Find the optimal tilt angle and compare output against a fixed angle."""
    daylight_factor = np.sin(((hour - 6) / 12.0) * np.pi) if 6 <= hour <= 18 else 0.0
    irradiance = float(np.clip(1000.0 * max(0.0, daylight_factor) * (1.0 - 0.85 * (clouds / 100.0)), 0.0, 1000.0))

    candidate_angles = np.linspace(0, 90, 91)
    grid = pd.DataFrame({
        "hour": [hour] * len(candidate_angles),
        "clouds": [clouds] * len(candidate_angles),
        "temp": [temp] * len(candidate_angles),
        "tilt_angle": candidate_angles,
        "irradiance": [irradiance] * len(candidate_angles),
    })

    preds = model.predict(grid)
    best_idx = int(np.argmax(preds))
    best_angle = float(candidate_angles[best_idx])
    best_power = float(preds[best_idx])

    fixed_df = pd.DataFrame({
        "hour": [hour],
        "clouds": [clouds],
        "temp": [temp],
        "tilt_angle": [fixed_angle],
        "irradiance": [irradiance],
    })
    fixed_power = float(model.predict(fixed_df)[0])
    gain_pct = ((best_power - fixed_power) / fixed_power * 100.0) if fixed_power > 0 else 0.0

    return best_angle, best_power, fixed_power, gain_pct, irradiance


def render_solar_3d_scene(angle: float, hour: int, clouds: float, temp: float, city: str):
    """Render an interactive 3D solar panel scene with semi-realistic weather effects."""
    safe_city = str(city).replace("\\", "\\\\").replace("'", "\\'").replace('"', "&quot;")

    html_code = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1.0" />
      <style>
        body {{
          margin: 0;
          overflow: hidden;
          background: #0b132b;
          font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        }}
        #hud {{
          position: absolute;
          top: 12px;
          left: 12px;
          background: rgba(11, 19, 43, 0.78);
          backdrop-filter: blur(8px);
          color: #f8fafc;
          padding: 11px 14px;
          border-radius: 10px;
          border: 1px solid rgba(251, 191, 36, 0.4);
          font-size: 13px;
          line-height: 1.55;
          pointer-events: none;
          max-width: calc(100% - 36px);
          box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
        }}
        #hud span {{
          color: #fbbf24;
          font-weight: 600;
        }}
        #hint {{
          position: absolute;
          bottom: 10px;
          right: 12px;
          color: rgba(248, 250, 252, 0.82);
          background: rgba(11, 19, 43, 0.65);
          padding: 5px 10px;
          border-radius: 6px;
          font-size: 11px;
          pointer-events: none;
        }}
        @media (max-width: 600px) {{
          #hud {{
            font-size: 11.5px;
            padding: 8px 11px;
            top: 8px;
            left: 8px;
          }}
          #hint {{
            font-size: 10px;
            bottom: 8px;
            right: 8px;
          }}
        }}
      </style>
    </head>
    <body>
      <div id="hud">
        <div>📍 Location: <span>{safe_city}</span></div>
        <div>📐 Optimal Tilt: <span>{angle:.1f}°</span></div>
        <div>🕒 Local Time: <span>{hour:02d}:00</span></div>
        <div>☁️ Clouds: <span>{clouds:.0f}%</span> &bull; 🌡️ Temp: <span>{temp:.1f}°C</span></div>
      </div>
      <div id="hint">Drag to orbit &bull; Scroll or pinch to zoom</div>

      <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
      <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
      <script>
        const targetAngleDeg = {float(angle)};
        const localHour = {int(hour)};
        const cloudPercent = {float(clouds)};

        const scene = new THREE.Scene();

        const isDay = localHour >= 6 && localHour <= 18;
        const isGolden = (localHour >= 6 && localHour <= 7) || (localHour >= 17 && localHour <= 19);
        const cloudFactor = Math.min(1, Math.max(0, cloudPercent / 100));

        let skyColor = new THREE.Color(0x38bdf8);
        if (!isDay) {{
          skyColor = new THREE.Color(0x070d1f);
        }} else if (isGolden) {{
          skyColor = new THREE.Color(0xf97316);
        }}
        const overcastColor = isDay ? new THREE.Color(0x64748b) : new THREE.Color(0x0f172a);
        skyColor.lerp(overcastColor, cloudFactor * 0.78);

        scene.background = skyColor;
        scene.fog = new THREE.FogExp2(skyColor.getHex(), 0.014 + cloudFactor * 0.02);

        const isMobile = window.innerWidth < 600;
        const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1000);
        camera.position.set(isMobile ? 9.2 : 7.5, isMobile ? 6.0 : 5.2, isMobile ? 10.2 : 8.5);

        const renderer = new THREE.WebGLRenderer({{ antialias: true, powerPreference: "high-performance" }});
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        renderer.setSize(window.innerWidth, window.innerHeight);
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.08;
        document.body.appendChild(renderer.domElement);

        const controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.07;
        controls.target.set(0, 1.5, 0);
        controls.maxPolarAngle = Math.PI / 2 - 0.04;

        const groundGeo = new THREE.CircleGeometry(35, 64);
        const groundMat = new THREE.MeshStandardMaterial({{
          color: isDay ? 0x1e293b : 0x0f172a,
          roughness: 0.82,
          metalness: 0.1
        }});
        const ground = new THREE.Mesh(groundGeo, groundMat);
        ground.rotation.x = -Math.PI / 2;
        ground.receiveShadow = true;
        scene.add(ground);

        const grid = new THREE.GridHelper(30, 30, 0xfbbf24, 0x334155);
        grid.position.y = 0.01;
        grid.material.opacity = 0.25;
        grid.material.transparent = true;
        scene.add(grid);

        const metalMat = new THREE.MeshStandardMaterial({{
          color: 0xcbd5e1,
          metalness: 0.88,
          roughness: 0.22
        }});

        const baseMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 1.1, 0.25, 32), metalMat);
        baseMesh.position.y = 0.125;
        baseMesh.castShadow = true;
        baseMesh.receiveShadow = true;
        scene.add(baseMesh);

        const poleMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.2, 2.2, 24), metalMat);
        poleMesh.position.y = 1.2;
        poleMesh.castShadow = true;
        scene.add(poleMesh);

        const pivot = new THREE.Group();
        pivot.position.set(0, 2.3, 0);
        scene.add(pivot);

        const frameGroup = new THREE.Group();
        pivot.add(frameGroup);

        const frameMat = new THREE.MeshStandardMaterial({{
          color: 0xf1f5f9,
          metalness: 0.9,
          roughness: 0.18
        }});
        const frameMesh = new THREE.Mesh(new THREE.BoxGeometry(3.8, 0.12, 2.4), frameMat);
        frameMesh.castShadow = true;
        frameMesh.receiveShadow = true;
        frameGroup.add(frameMesh);

        const cellCanvas = document.createElement('canvas');
        cellCanvas.width = 512;
        cellCanvas.height = 512;
        const ctx = cellCanvas.getContext('2d');
        ctx.fillStyle = '#0c2d57';
        ctx.fillRect(0, 0, 512, 512);
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 3;
        for (let i = 0; i <= 8; i++) {{
          ctx.beginPath();
          ctx.moveTo(i * 64, 0);
          ctx.lineTo(i * 64, 512);
          ctx.stroke();
        }}
        for (let j = 0; j <= 6; j++) {{
          ctx.beginPath();
          ctx.moveTo(0, j * (512 / 6));
          ctx.lineTo(512, j * (512 / 6));
          ctx.stroke();
        }}
        const cellTexture = new THREE.CanvasTexture(cellCanvas);

        const panelMat = new THREE.MeshStandardMaterial({{
          map: cellTexture,
          metalness: 0.68,
          roughness: 0.14,
          clearcoat: 0.45,
          clearcoatRoughness: 0.12
        }});
        const panelSurface = new THREE.Mesh(new THREE.BoxGeometry(3.62, 0.04, 2.22), panelMat);
        panelSurface.position.y = 0.06;
        frameGroup.add(panelSurface);

        const hemiLight = new THREE.HemisphereLight(
          isDay ? 0xffffff : 0x334155,
          0x1e293b,
          isDay ? (0.9 - cloudFactor * 0.35) : 0.35
        );
        scene.add(hemiLight);

        const sunAngle = ((localHour - 6) / 12) * Math.PI;
        const sunRadius = 14;
        const sunX = -Math.cos(sunAngle) * sunRadius;
        const sunY = Math.max(1.8, Math.sin(sunAngle) * sunRadius);
        const sunZ = -5;

        const sunLight = new THREE.DirectionalLight(
          isGolden ? 0xffedd5 : 0xffffff,
          isDay ? Math.max(0.28, (1.45 - cloudFactor * 1.0)) : 0.12
        );
        sunLight.position.set(sunX, sunY, sunZ);
        sunLight.castShadow = true;
        sunLight.shadow.mapSize.width = 1024;
        sunLight.shadow.mapSize.height = 1024;
        scene.add(sunLight);

        const sunSphere = new THREE.Mesh(
          new THREE.SphereGeometry(0.9, 24, 24),
          new THREE.MeshBasicMaterial({{ color: isGolden ? 0xfb923c : 0xfde047 }})
        );
        sunSphere.position.copy(sunLight.position);
        sunSphere.visible = isDay && cloudPercent < 85;
        scene.add(sunSphere);

        if (!isDay && cloudPercent < 60) {{
          const starGeo = new THREE.BufferGeometry();
          const starCount = 250;
          const starPos = new Float32Array(starCount * 3);
          for (let i = 0; i < starCount * 3; i += 3) {{
            starPos[i] = (Math.random() - 0.5) * 60;
            starPos[i + 1] = 6 + Math.random() * 20;
            starPos[i + 2] = (Math.random() - 0.5) * 60;
          }}
          starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
          const stars = new THREE.Points(
            starGeo,
            new THREE.PointsMaterial({{ color: 0xffffff, size: 0.12 }})
          );
          scene.add(stars);
        }}

        const cloudsGroup = new THREE.Group();
        scene.add(cloudsGroup);
        const cloudCount = Math.floor((cloudPercent / 100) * 14);
        const cloudMat = new THREE.MeshStandardMaterial({{
          color: cloudPercent > 70 ? 0x64748b : 0xf1f5f9,
          roughness: 0.95,
          transparent: true,
          opacity: 0.88
        }});

        for (let c = 0; c < cloudCount; c++) {{
          const singleCloud = new THREE.Group();
          const puffs = 3 + Math.floor(Math.random() * 3);
          for (let p = 0; p < puffs; p++) {{
            const puff = new THREE.Mesh(
              new THREE.SphereGeometry(0.7 + Math.random() * 0.5, 16, 16),
              cloudMat
            );
            puff.position.set(p * 0.65, (Math.random() - 0.5) * 0.25, (Math.random() - 0.5) * 0.4);
            singleCloud.add(puff);
          }}
          singleCloud.position.set(
            (Math.random() - 0.5) * 24,
            6.5 + Math.random() * 2.5,
            -4 + (Math.random() - 0.5) * 14
          );
          cloudsGroup.add(singleCloud);
        }}

        let rainSystem = null;
        if (cloudPercent >= 75) {{
          const rainCount = 600;
          const rainGeo = new THREE.BufferGeometry();
          const rainPositions = new Float32Array(rainCount * 3);
          for (let i = 0; i < rainCount * 3; i += 3) {{
            rainPositions[i] = (Math.random() - 0.5) * 20;
            rainPositions[i + 1] = Math.random() * 12;
            rainPositions[i + 2] = (Math.random() - 0.5) * 20;
          }}
          rainGeo.setAttribute('position', new THREE.BufferAttribute(rainPositions, 3));
          const rainMat = new THREE.PointsMaterial({{
            color: 0x93c5fd,
            size: 0.08,
            transparent: true,
            opacity: 0.65
          }});
          rainSystem = new THREE.Points(rainGeo, rainMat);
          scene.add(rainSystem);
        }}

        const targetRad = THREE.MathUtils.degToRad(targetAngleDeg);

        function animate() {{
          requestAnimationFrame(animate);

          // Faster, smooth tilt synchronization when location or weather mode changes
          pivot.rotation.x += (targetRad - pivot.rotation.x) * 0.14;

          cloudsGroup.children.forEach((cloud, idx) => {{
            cloud.position.x += 0.008 + (idx % 3) * 0.002;
            if (cloud.position.x > 14) cloud.position.x = -14;
          }});

          if (rainSystem) {{
            const pos = rainSystem.geometry.attributes.position.array;
            for (let i = 1; i < pos.length; i += 3) {{
              pos[i] -= 0.22;
              if (pos[i] < 0) pos[i] = 12;
            }}
            rainSystem.geometry.attributes.position.needsUpdate = true;
          }}

          controls.update();
          renderer.render(scene, camera);
        }}

        animate();

        window.addEventListener('resize', () => {{
          camera.aspect = window.innerWidth / window.innerHeight;
          camera.updateProjectionMatrix();
          renderer.setSize(window.innerWidth, window.innerHeight);
        }});
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=450 if window_height_mobile_safe := True else 460)


# --- Main Application UI ---
st.title("☀️ Solar Panel Tilt Angle Optimization System")
st.caption("AI-driven simulation using live weather and local time with an interactive 3D scene")

model = train_solar_model()
default_api_key = st.secrets.get("OPENWEATHER_API_KEY", "")

with st.sidebar:
    st.header("⚙️ Location & Weather Settings")
    city = st.text_input("City Name", value="Tebessa")
    api_key = st.text_input(
        "OpenWeatherMap API Key",
        value=default_api_key,
        type="password",
        help="Automatically loaded from st.secrets['OPENWEATHER_API_KEY'] when configured.",
    )
    fixed_angle = st.slider("Fixed Panel Angle for Comparison (°)", min_value=0.0, max_value=90.0, value=30.0, step=1.0)
    manual_override = st.checkbox("Manual weather & time override", value=False)

hour = int(datetime.now(timezone.utc).hour)
local_time_str = datetime.now(timezone.utc).strftime("%H:%M")
clouds = 15.0
temp = 24.0
city_display = city

if not manual_override and api_key:
    try:
        weather = fetch_weather_data(city, api_key)
        hour = weather["hour"]
        local_time_str = weather["local_time_str"]
        clouds = weather["clouds"]
        temp = weather["temp"]
        city_display = weather["city_resolved"]
        st.success(f"Live weather updated for {city_display} (Local Time: {local_time_str})")
    except Exception as exc:
        st.warning(f"Could not fetch live weather ({exc}); falling back to default/editable values.")

if manual_override:
    with st.sidebar:
        hour = st.slider("Local Hour", min_value=0, max_value=23, value=hour)
        clouds = st.slider("Cloud Cover (%)", min_value=0.0, max_value=100.0, value=clouds)
        temp = st.slider("Temperature (°C)", min_value=-5.0, max_value=50.0, value=temp)
        local_time_str = f"{hour:02d}:00"

best_angle, best_power, fixed_power, gain_pct, irradiance = predict_optimal_angle(
    model=model,
    hour=hour,
    clouds=clouds,
    temp=temp,
    fixed_angle=fixed_angle,
)

# Key Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Recommended Optimal Tilt", f"{best_angle:.1f}°")
col2.metric("Optimal Tilt Output", f"{best_power:.1f} W/m²", f"{gain_pct:+.1f}% vs. Fixed")
col3.metric("Estimated Irradiance", f"{irradiance:.0f} W/m²")
col4.metric("Local Weather", f"{temp:.1f}°C | Clouds {clouds:.0f}%", f"Time {local_time_str}")

st.divider()

# --- Interactive 3D Simulation with Quick Weather Presets ---
st.subheader("🌐 Interactive 3D Solar & Weather Simulation")

weather_mode = st.radio(
    "Select weather source for the 3D scene:",
    options=[
        "📡 Live City Weather",
        "☀️ Sunny Noon (13:00)",
        "⛅ Partly Cloudy (11:00)",
        "🌧️ Cloudy & Rainy (15:00)",
        "🌅 Sunset (18:00)",
        "🌙 Clear Night (22:00)",
    ],
    horizontal=True,
)

sim_angle = best_angle
sim_hour = hour
sim_clouds = clouds
sim_temp = temp
sim_city = city_display

if weather_mode == "☀️ Sunny Noon (13:00)":
    sim_hour, sim_clouds, sim_temp = 13, 5, 31.0
    sim_angle, _, _, _, _ = predict_optimal_angle(model, sim_hour, sim_clouds, sim_temp, fixed_angle)
    sim_city = f"{city_display} (Preview: Sunny)"
elif weather_mode == "⛅ Partly Cloudy (11:00)":
    sim_hour, sim_clouds, sim_temp = 11, 45, 23.5
    sim_angle, _, _, _, _ = predict_optimal_angle(model, sim_hour, sim_clouds, sim_temp, fixed_angle)
    sim_city = f"{city_display} (Preview: Partly Cloudy)"
elif weather_mode == "🌧️ Cloudy & Rainy (15:00)":
    sim_hour, sim_clouds, sim_temp = 15, 90, 16.0
    sim_angle, _, _, _, _ = predict_optimal_angle(model, sim_hour, sim_clouds, sim_temp, fixed_angle)
    sim_city = f"{city_display} (Preview: Rainy)"
elif weather_mode == "🌅 Sunset (18:00)":
    sim_hour, sim_clouds, sim_temp = 18, 20, 21.0
    sim_angle, _, _, _, _ = predict_optimal_angle(model, sim_hour, sim_clouds, sim_temp, fixed_angle)
    sim_city = f"{city_display} (Preview: Sunset)"
elif weather_mode == "🌙 Clear Night (22:00)":
    sim_hour, sim_clouds, sim_temp = 22, 10, 14.0
    sim_angle, _, _, _, _ = predict_optimal_angle(model, sim_hour, sim_clouds, sim_temp, fixed_angle)
    sim_city = f"{city_display} (Preview: Night)"

render_solar_3d_scene(
    angle=sim_angle,
    hour=sim_hour,
    clouds=sim_clouds,
    temp=sim_temp,
    city=sim_city,
)