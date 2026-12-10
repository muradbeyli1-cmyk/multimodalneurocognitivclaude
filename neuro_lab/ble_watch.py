"""
Bluetooth Low Energy nəbz saatı dəstəyi (bleak).

Standart GATT 'Heart Rate Service' (0x180D) / 'Heart Rate Measurement' (0x2A37)
istifadə olunur - əksər idman qolbaqları/saatlar (Polar, Garmin 'broadcast HR',
Xiaomi Band 'HR broadcast', Amazfit və s.) bu xidməti dəstəkləyir.

Saat olmadıqda və ya 'bleak' quraşdırılmadıqda proqram XƏTA VERMİR - yalnız status
mətni dəyişir və nəbz rPPG-dən götürülür.
"""
from __future__ import annotations

import asyncio
import threading
import time

try:
    from bleak import BleakClient, BleakScanner
    BLEAK_OK = True
except Exception:  # bleak yoxdur
    BleakClient = BleakScanner = None
    BLEAK_OK = False

HR_SERVICE = "0000180d-0000-1000-8000-00805f9b34fb"
HR_CHAR = "00002a37-0000-1000-8000-00805f9b34fb"


class BleHeartRate:
    def __init__(self) -> None:
        self.available = BLEAK_OK
        self.status = "BLE: hazırdır" if BLEAK_OK else "BLE: 'bleak' quraşdırılmayıb (rPPG işləyir)"
        self.devices: dict[str, str] = {}
        self.scanning = False
        self.connecting = False
        self.connected = False
        self.hr: int | None = None
        self.last_update = 0.0
        self.device_label = ""
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._client = None

    # ------------------------------------------------------------ loop
    def _ensure_loop(self) -> bool:
        if not self.available:
            return False
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
            self._thread.start()
        return True

    def _submit(self, coro) -> None:
        if self._ensure_loop():
            asyncio.run_coroutine_threadsafe(coro, self._loop)

    # ------------------------------------------------------------ public
    def scan(self, timeout: float = 6.0) -> None:
        if not self.available:
            return
        if self.scanning:
            return
        self._submit(self._scan(timeout))

    def connect(self, label: str) -> None:
        addr = self.devices.get(label)
        if not self.available or not addr or self.connecting:
            return
        self.device_label = label
        self._submit(self._connect(addr))

    def disconnect(self) -> None:
        if self.available and self._loop is not None:
            self._submit(self._disconnect())

    def shutdown(self) -> None:
        try:
            if self._loop is not None and self._client is not None:
                fut = asyncio.run_coroutine_threadsafe(self._disconnect(), self._loop)
                fut.result(timeout=3)
        except Exception:
            pass
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)

    def get_hr(self):
        """Son 5 saniyədə yenilənmiş nəbz (yoxdursa None)."""
        if self.connected and self.hr and (time.time() - self.last_update) < 5.0:
            return self.hr
        return None

    # ------------------------------------------------------------ async
    async def _scan(self, timeout: float) -> None:
        self.scanning = True
        self.status = "BLE: cihazlar axtarılır..."
        try:
            try:
                found = await BleakScanner.discover(timeout=timeout, return_adv=True)
                items = []
                for addr, (dev, adv) in found.items():
                    name = dev.name or adv.local_name or "Naməlum"
                    uuids = [u.lower() for u in (adv.service_uuids or [])]
                    items.append((HR_SERVICE in uuids, name, addr))
            except TypeError:  # köhnə bleak
                devs = await BleakScanner.discover(timeout=timeout)
                items = [(False, d.name or "Naməlum", d.address) for d in devs]
            items.sort(key=lambda x: (not x[0], x[1] == "Naməlum", x[1]))
            self.devices = {
                f"{'♥ ' if hr else ''}{name} [{addr[-8:]}]": addr for hr, name, addr in items
            }
            self.status = (f"BLE: {len(self.devices)} cihaz tapıldı"
                           if self.devices else "BLE: cihaz tapılmadı (rPPG ilə davam)")
        except Exception as exc:
            self.status = f"BLE xətası (davam edilir): {str(exc)[:60]}"
        finally:
            self.scanning = False

    async def _connect(self, address: str) -> None:
        self.connecting = True
        self.status = "BLE: qoşulur..."
        try:
            await self._disconnect()
            client = BleakClient(address, disconnected_callback=self._on_disconnect)
            await client.connect(timeout=12.0)
            await client.start_notify(HR_CHAR, self._on_hr)
            self._client = client
            self.connected = True
            self.status = f"BLE: qoşuldu ✔ {self.device_label}"
        except Exception as exc:
            self.connected = False
            self._client = None
            self.status = f"BLE qoşulmadı (rPPG ilə davam): {str(exc)[:50]}"
        finally:
            self.connecting = False

    async def _disconnect(self) -> None:
        client, self._client = self._client, None
        self.connected = False
        self.hr = None
        if client is not None:
            try:
                if client.is_connected:
                    try:
                        await client.stop_notify(HR_CHAR)
                    except Exception:
                        pass
                    await client.disconnect()
            except Exception:
                pass
        if self.available:
            self.status = "BLE: ayrıldı"

    def _on_disconnect(self, _client) -> None:
        self.connected = False
        self.hr = None
        self.status = "BLE: bağlantı kəsildi (rPPG ilə davam)"

    def _on_hr(self, _sender, data: bytearray) -> None:
        try:
            flags = data[0]
            if flags & 0x01:
                value = int.from_bytes(data[1:3], "little")
            else:
                value = data[1]
            if 30 <= value <= 220:
                self.hr = int(value)
                self.last_update = time.time()
        except Exception:
            pass
