import os
import re
import tempfile

from flask import Blueprint, render_template, request, redirect, url_for, session, flash, send_file, jsonify

from services.peminat_service import (
    PeminatDataError,
    analisis_sekolah,
    cari_sekolah,
    daftar_sekolah_options,
    dataset_status,
    export_sekolah_excel,
    filter_options,
    ringkasan_umum,
)

peminat_bp = Blueprint('peminat', __name__)


def _int_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@peminat_bp.route('/peminat')
def peminat():
    if 'user' not in session:
        return redirect(url_for('auth.login'))

    q = (request.args.get('sekolah') or '').strip()
    tahun = _int_or_none(request.args.get('tahun'))
    jenis = (request.args.get('jenis') or '').strip().upper() or None
    kota = (request.args.get('kota') or '').strip().upper() or None

    try:
        options = filter_options()
        sekolah_options = daftar_sekolah_options()
    except PeminatDataError as exc:
        return render_template('peminat.html', data_error=str(exc), files=dataset_status(), q=q)

    analisis = None
    kandidat = []
    if q:
        kandidat = cari_sekolah(q)
        if len(kandidat) == 1:
            analisis = analisis_sekolah(kandidat[0]['sekolah_key'])
        elif not kandidat:
            flash(f'Sekolah "{q}" tidak ditemukan di dataset peminat.', 'warning')

    ringkasan = None
    if analisis is None:
        if jenis and jenis not in options['jenis']:
            jenis = None
        ringkasan = ringkasan_umum(tahun=tahun, jenis=jenis, kota=kota)

    return render_template(
        'peminat.html',
        data_error=None,
        q=q,
        analisis=analisis,
        kandidat=kandidat if analisis is None else [],
        ringkasan=ringkasan,
        options=options,
        sekolah_options=sekolah_options,
        selected_tahun=tahun,
        selected_jenis=jenis,
        selected_kota=kota,
    )


@peminat_bp.route('/api/peminat/sekolah')
def api_peminat_sekolah():
    if 'user' not in session:
        return jsonify({"ok": False, "error": "unauthorized"}), 401
    key = (request.args.get('key') or '').strip()
    if not key:
        return jsonify({"ok": False, "error": "Parameter key wajib diisi."}), 400
    try:
        hasil = analisis_sekolah(key)
    except PeminatDataError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    if hasil is None:
        return jsonify({"ok": False, "error": "Sekolah tidak ditemukan."}), 404
    return jsonify({"ok": True, **hasil})


@peminat_bp.route('/peminat/download')
def download_peminat():
    if 'user' not in session:
        return redirect(url_for('auth.login'))
    key = (request.args.get('key') or '').strip()
    fd, path = tempfile.mkstemp(suffix=".xlsx")
    os.close(fd)
    try:
        result = export_sekolah_excel(key, path)
    except PeminatDataError as exc:
        flash(str(exc), 'error')
        return redirect(url_for('peminat.peminat'))
    if result is None:
        flash('Sekolah tidak ditemukan.', 'warning')
        return redirect(url_for('peminat.peminat'))
    safe_name = re.sub(r'[^A-Za-z0-9]+', '_', key).strip('_') or 'sekolah'
    return send_file(path, as_attachment=True, download_name=f"Analisis_Peminat_{safe_name}.xlsx")
