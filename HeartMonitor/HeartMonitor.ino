#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <DNSServer.h>
#include <esp_system.h>
#include <esp_timer.h>
#include "sample_packet.h"
#include "config.h"
#include "web_page.h"
#include <Wire.h>
#include <Adafruit_ADS1X15.h>

Adafruit_ADS1115 ads;

WebServer server(80);
DNSServer dnsServer;
uint16_t samples[Config::SAMPLE_COUNT] = {};
size_t writeIndex = 0;
size_t sampleCount = 0;
portMUX_TYPE sampleMux = portMUX_INITIALIZER_UNLOCKED;
TaskHandle_t samplingTask = nullptr;
esp_timer_handle_t samplingTimer = nullptr;
uint32_t missedSamples = 0;
uint32_t minIntervalUs = UINT32_MAX, maxIntervalUs = 0;
uint32_t totalSamples = 0;
uint32_t sampleSession = 0;
uint8_t currentLeadStatus = 0;
volatile float latestBatteryV = 0.0f;

// Shared measurement path for the local display and a possible future MQTT integration.
void recordSample(uint16_t value) {
  portENTER_CRITICAL(&sampleMux);
  currentLeadStatus = value >> 14;
  // Start a distinct measurement session when the sequence counter wraps.
  if (totalSamples == UINT32_MAX) {
    ++sampleSession;
    totalSamples = 0; writeIndex = 0; sampleCount = 0;
  }
  samples[writeIndex] = value;
  writeIndex = (writeIndex + 1) % Config::SAMPLE_COUNT;
  if (sampleCount < Config::SAMPLE_COUNT) ++sampleCount;
  ++totalSamples;
  portEXIT_CRITICAL(&sampleMux);
}

// Preserve missing timer events as positions on the time axis.
// Do not invent ADC values or restart the session for brief delays.
void recordMissingSamples(uint32_t count) {
  if (!count) return;
  portENTER_CRITICAL(&sampleMux);
  SamplePacket::insertMissing(samples, Config::SAMPLE_COUNT, writeIndex,
      sampleCount, totalSamples, sampleSession, count);
  missedSamples+=count;
  portEXIT_CRITICAL(&sampleMux);
}

// The timer only signals an event; calibrated ADC reads run in a dedicated task.
void samplingTick(void*) {
  if (samplingTask) xTaskNotifyGive(samplingTask);
}
void samplingWorker(void*) {
  int64_t previousUs = 0;
  unsigned int samplesSinceYield = 0;
  for (;;) {
    const uint32_t ticks = ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    const int64_t nowUs = esp_timer_get_time();
    const uint32_t elapsedUs = previousUs ? static_cast<uint32_t>(nowUs - previousUs) : 0;
    // For accumulated events, take one current measurement and record missing
    // events as gaps. Jitter alone does not reset the session.
    if (ticks > 1) recordMissingSamples(ticks-1);
    if (elapsedUs) {
      portENTER_CRITICAL(&sampleMux);
      minIntervalUs = min(minIntervalUs, elapsedUs);
      maxIntervalUs = max(maxIntervalUs, elapsedUs);
      portEXIT_CRITICAL(&sampleMux);
    }
    previousUs = nowUs;
    // ADS1115 se 16-bit analog value read karo aur millivolts mein convert karo
    int16_t adc0 = ads.readADC_SingleEnded(0);
    const uint16_t millivolts = (uint16_t)(ads.computeVolts(adc0) * 1000.0);
    const uint8_t leads = (digitalRead(Config::LEAD_OFF_MINUS_PIN) == HIGH ? 1 : 0)
                        | (digitalRead(Config::LEAD_OFF_PLUS_PIN) == HIGH ? 2 : 0);
    recordSample(SamplePacket::packSample(millivolts, leads));
    static uint16_t batCounter = 0;
    if (batCounter == 0) {
      int16_t rawBat = ads.readADC_SingleEnded(3);
      float vNow = ads.computeVolts(rawBat) * 2.0f;
      if (vNow > 2.5f && vNow < 4.5f) {
        latestBatteryV = (latestBatteryV == 0.0f) ? vNow : (latestBatteryV * 0.8f + vNow * 0.2f);
      }
    }
    batCounter = (batCounter + 1) % 1000;
    // With a persistent backlog, ulTaskNotifyTake would no longer block.
    // Regularly let the web server and idle task run on the single C3 core.
    if (++samplesSinceYield >= 16) { samplesSinceYield=0;vTaskDelay(1); }
  }
}

void sendSamples() {
  // Only copy under the lock; build strings and send HTTP outside it.
  static uint16_t snapshot[Config::SAMPLE_COUNT];
  size_t count, index;uint32_t total, missed, minUs, maxUs;uint8_t leads;
  portENTER_CRITICAL(&sampleMux);
  memcpy(snapshot, samples, sizeof(samples));
  count=sampleCount;index=writeIndex;total=totalSamples;leads=currentLeadStatus;
  missed=missedSamples;minUs=minIntervalUs;maxUs=maxIntervalUs;
  portEXIT_CRITICAL(&sampleMux);
  String json;
  json.reserve(Config::SAMPLE_COUNT * 5 + 160);
  json = "{\"intervalUs\":";
  json += Config::SAMPLE_INTERVAL_US;
  json += ",\"total\":";
  json += total;
  json += ",\"gain\":";
  json += Config::ECG_GAIN;
  json += ",\"referenceMv\":";
  json += Config::ECG_REFERENCE_MV;
  json += ",\"unit\":\"mV-output\",\"values\":[";
  const size_t first = (index + Config::SAMPLE_COUNT - count) % Config::SAMPLE_COUNT;
  for (size_t i = 0; i < count; ++i) {
    if (i) json += ',';
    const uint16_t word = snapshot[(first + i) % Config::SAMPLE_COUNT];
    if ((word >> 14) || (word & SamplePacket::VALUE_MASK) == SamplePacket::MISSING_SAMPLE) json += "null";
    else json += word & SamplePacket::VALUE_MASK;
  }
  json += "],\"leadOff\":[";
  for (size_t i = 0; i < count; ++i) {
    if (i) json += ',';
    json += snapshot[(first + i) % Config::SAMPLE_COUNT] >> 14;
  }
  json += "],\"leadStatus\":";
  json += leads;
  json += ",\"timing\":{\"missed\":";json += missed;
  json += ",\"minIntervalUs\":";json += minUs == UINT32_MAX ? 0 : minUs;
  json += ",\"maxIntervalUs\":";json += maxUs;json += "}}";
  server.sendHeader("Cache-Control", "no-store");
  server.send(200, "application/json", json);
}

void sendSamplePacket() {
  uint32_t after = 0, requestedSession = 0;
  const bool hasCursor = server.hasArg("after") && server.hasArg("session");
  if ((server.hasArg("after") || server.hasArg("session")) &&
      (!hasCursor || !SamplePacket::parseUint32(server.arg("after").c_str(), after) ||
       !SamplePacket::parseUint32(server.arg("session").c_str(), requestedSession))) {
    server.send(400, "text/plain", "Invalid measurement cursor");
    return;
  }
  // Fixed packet size: no JSON generation or dynamic measurement strings.
  static uint8_t packet[SamplePacket::HEADER_BYTES + SamplePacket::MAX_VALUES * 2];
  portENTER_CRITICAL(&sampleMux);
  const auto range = SamplePacket::selectRange(totalSamples, sampleCount, after,
                                               hasCursor && requestedSession == sampleSession);
  const size_t length = SamplePacket::encode(packet, sampleSession, range, totalSamples,
      Config::SAMPLE_INTERVAL_US, Config::ECG_GAIN, Config::ECG_REFERENCE_MV,
      samples, Config::SAMPLE_COUNT, writeIndex, sampleCount, currentLeadStatus);
  portEXIT_CRITICAL(&sampleMux);
  server.sendHeader("Cache-Control", "no-store");
  server.setContentLength(length);
  server.send(200, "application/octet-stream", "");
  server.sendContent(reinterpret_cast<const char*>(packet), length);
}

// Unknown HTTP requests include captive portal checks from
// Android, Apple, and Windows. Redirect to the local IP so that
// relative API requests remain on the same origin.
void redirectToPortal() {
  server.sendHeader("Cache-Control", "no-store");
  server.sendHeader("Location", String("http://") + WiFi.softAPIP().toString() + "/", true);
  server.send(302, "text/plain", "Open local measurement display");
}
// LiPo 3.7V Voltage to Percentage (Accurate Curve)
int voltageToPercent(float v) {
  if (v >= 4.20) return 100;
  if (v <= 3.30) return 0;
  if (v >= 4.00) return map((int)(v * 100), 400, 420, 80, 100);
  if (v >= 3.80) return map((int)(v * 100), 380, 400, 45, 80);
  if (v >= 3.65) return map((int)(v * 100), 365, 380, 15, 45);
  return map((int)(v * 100), 330, 365, 0, 15);
}
void setup() {
  Serial.begin(115200);
  sampleSession = esp_random();
  //pinMode(Config::SENSOR_PIN, INPUT);
  // ESP32-C3 SuperMini ke liye I2C pins (SDA = 8, SCL = 9) initialize karein
  Wire.begin(8, 9);
  Wire.setClock(100000);
  pinMode(Config::LEAD_OFF_MINUS_PIN, INPUT);
  pinMode(Config::LEAD_OFF_PLUS_PIN, INPUT);
  //analogReadResolution(12);
  //analogSetPinAttenuation(Config::SENSOR_PIN, ADC_11db);
  // AD8232 ka output ~1.65V DC hota hai. GAIN_ONE set karne se range +/- 4.096V ho jati hai, 
  // jisse signal clip nahi hoga aur quality best aayegi.
  ads.setGain(GAIN_ONE); 
  ads.setDataRate(RATE_ADS1115_860SPS); // ADS1115 ko uski max speed par set kiya

  if (!ads.begin()) {
    Serial.println("Failed to initialize ADS1115.");
  }
  Wire.setClock(100000);
  WiFi.mode(WIFI_AP_STA);
  if (!WiFi.softAP(Config::AP_SSID, Config::AP_PASSWORD)) {
    Serial.println("Could not start hotspot.");
    return;
  }
  WiFi.begin("Naman's S23", "seven@25");
  Serial.print("Connecting to Phone Hotspot");
  for (int i = 0; i < 20 && WiFi.status() != WL_CONNECTED; i++) {
    delay(500);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("\nPhone Hotspot IP: http://");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\nHotspot not found. Backup AP: http://192.168.4.1");
  }
  // AP startup is asynchronous; retry briefly if necessary.
  bool powerApplied = false;
  for (unsigned int attempt = 0; attempt < 10; ++attempt) {
    if (WiFi.setTxPower(Config::WIFI_TX_POWER)) {
      powerApplied = true;
      break;
    }
    delay(20);
  }
  if (powerApplied) {
    Serial.print("Wi-Fi transmit power limit (dBm): ");
    Serial.println(static_cast<int>(WiFi.getTxPower()) / 4.0f, 2);
  } else {
    Serial.println("Could not reduce Wi-Fi transmit power.");
  }
  // Resolve all hotspot DNS names to this ESP.
  dnsServer.start(53, "*", WiFi.softAPIP());
  server.on("/", HTTP_GET, []() {
    server.sendHeader("Cache-Control", "no-store");
    server.send_P(200, "text/html; charset=utf-8", WEB_PAGE);
  });
  server.on("/api/samples", HTTP_GET, sendSamples);
  server.on("/api/samples.bin", HTTP_GET, sendSamplePacket);
  server.on("/api/battery", HTTP_GET, []() {
    float v_bat = latestBatteryV;
    int pct = voltageToPercent(v_bat);
    String json = "{\"voltage\":" + String(v_bat, 2) + ",\"percent\":" + String(pct) + "}";
    server.sendHeader("Cache-Control", "no-store");
    server.send(200, "application/json", json);
  });
  server.on("/favicon.ico", HTTP_GET, []() { server.send(204); });
  server.onNotFound(redirectToPortal);
  server.begin();
  Serial.print("Wi-Fi: ");
  Serial.println(Config::AP_SSID);
  Serial.print("Web page: http://");
  Serial.println(WiFi.softAPIP());
  // Perform initial calibration before starting periodic acquisition.
  //analogReadMilliVolts(Config::SENSOR_PIN);
  if (xTaskCreate(samplingWorker, "ecg-sampling", 4096, nullptr, 3, &samplingTask) != pdPASS) {
    Serial.println("Could not start acquisition task.");return;
  }
  esp_timer_create_args_t timerArgs = {};
  timerArgs.callback = samplingTick;timerArgs.name = "ecg-sampling";
  if (esp_timer_create(&timerArgs, &samplingTimer) != ESP_OK ||
      esp_timer_start_periodic(samplingTimer, Config::SAMPLE_INTERVAL_US) != ESP_OK) {
    Serial.println("Could not start acquisition timer.");
    vTaskDelete(samplingTask);samplingTask=nullptr;return;
  }
  Serial.printf("Sampling rate: %lu samples/s\n", 1000000UL / Config::SAMPLE_INTERVAL_US);
}

void loop() {
  dnsServer.processNextRequest();
  server.handleClient();
}
