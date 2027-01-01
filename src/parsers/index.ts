import { unzipSync } from 'fflate';
import type { ParseResult } from '../types/medical';
import { parseAnalyzePair } from './analyzeParser';
import { parseDicomFiles } from './dicomParser';
import { parseImageFiles } from './imageParser';
import { parseMincFile } from './mincParser';
import { parseNiftiFile } from './niftiParser';
import { parseTiffFiles } from './tiffParser';

function getBaseName(fileName: string): string {
  return fileName.replace(/\.[^.]+$/, '').toLowerCase();
}

function getExtLower(fileName: string): string {
  const lower = fileName.toLowerCase();
  if (lower.endsWith('.nii.gz')) return '.nii.gz';
  if (lower.endsWith('.mnc.gz')) return '.mnc.gz';
  const dot = lower.lastIndexOf('.');
  return dot >= 0 ? lower.slice(dot) : '';
}

function shouldSkipZipEntry(path: string): boolean {
  if (path.endsWith('/')) return true;
  const parts = path.split('/');
  const base = parts[parts.length - 1];
  if (!base || base.startsWith('.') || base.startsWith('._')) return true;
  if (parts.some((p) => p === '__MACOSX')) return true;
  if (base.toUpperCase() === 'DICOMDIR') return true;
  return false;
}

async function expandZipFiles(inputFiles: File[], warnings: string[], errors: string[]): Promise<File[]> {
  const out: File[] = [];
  for (const file of inputFiles) {
    if (getExtLower(file.name) === '.zip') {
      try {
        const buffer = new Uint8Array(await file.arrayBuffer());
        const entries = unzipSync(buffer);
        let extractedCount = 0;
        for (const [entryPath, data] of Object.entries(entries)) {
          if (shouldSkipZipEntry(entryPath) || data.byteLength === 0) continue;
          const baseName = entryPath.split('/').pop() ?? entryPath;
          const copy = new Uint8Array(data.byteLength);
          copy.set(data);
          out.push(new File([copy], baseName));
          extractedCount++;
        }
        if (extractedCount === 0) {
          warnings.push(`El archivo ZIP "${file.name}" no contiene archivos médicos válidos.`);
        }
      } catch (err) {
        errors.push(
          err instanceof Error
            ? `No se pudo descomprimir "${file.name}": ${err.message}`
            : `Error al descomprimir "${file.name}".`
        );
      }
    } else {
      out.push(file);
    }
  }
  return out;
}

async function isDicomMagic(file: File): Promise<boolean> {
  if (file.size < 132) return false;
  try {
    const slice = await file.slice(128, 132).arrayBuffer();
    const bytes = new Uint8Array(slice);
    return (
      bytes[0] === 0x44 && // D
      bytes[1] === 0x49 && // I
      bytes[2] === 0x43 && // C
      bytes[3] === 0x4d    // M
    );
  } catch {
    return false;
  }
}

export async function parseMedicalFiles(fileList: FileList | File[]): Promise<ParseResult> {
  const rawFiles = Array.from(fileList);
  const result: ParseResult = { volumes: [], warnings: [], errors: [] };
  if (rawFiles.length === 0) return result;

  const files = await expandZipFiles(rawFiles, result.warnings, result.errors);
  if (files.length === 0) return result;

  const dicomFiles: File[] = [];
  const niftiFiles: File[] = [];
  const mincFiles: File[] = [];
  const tiffFiles: File[] = [];
  const imageFiles: File[] = [];
  const hdrMap = new Map<string, File>();
  const imgMap = new Map<string, File>();

  for (const file of files) {
    const ext = getExtLower(file.name);
    if (ext === '.nii' || ext === '.nii.gz') {
      niftiFiles.push(file);
    } else if (ext === '.mnc' || ext === '.mnc.gz') {
      mincFiles.push(file);
    } else if (ext === '.hdr') {
      hdrMap.set(getBaseName(file.name), file);
    } else if (ext === '.img') {
      imgMap.set(getBaseName(file.name), file);
    } else if (ext === '.tif' || ext === '.tiff') {
      tiffFiles.push(file);
    } else if (ext === '.png' || ext === '.jpg' || ext === '.jpeg' || ext === '.webp' || ext === '.bmp') {
      imageFiles.push(file);
    } else if (ext === '.dcm' || ext === '.dicom' || ext === '.ima' || ext === '') {
      if (ext === '.dcm' || ext === '.dicom' || ext === '.ima' || (await isDicomMagic(file))) {
        dicomFiles.push(file);
      } else {
        result.warnings.push(`Formato no reconocido: "${file.name}".`);
      }
    } else {
      // Final DICOM magic check for extensionless hospital files
      if (await isDicomMagic(file)) {
        dicomFiles.push(file);
      } else {
        result.warnings.push(`Extensión no soportada: "${file.name}".`);
      }
    }
  }

  // Pair Analyze .hdr + .img
  for (const [base, hdrFile] of hdrMap.entries()) {
    const imgFile = imgMap.get(base);
    if (imgFile) {
      try {
        result.volumes.push(await parseAnalyzePair(hdrFile, imgFile));
      } catch (err) {
        result.errors.push(err instanceof Error ? err.message : `Error al leer Analyze "${hdrFile.name}".`);
      }
      imgMap.delete(base);
    } else {
      result.warnings.push(
        `Falta el archivo "${base}.img" correspondiente a "${hdrFile.name}". Selecciona ambos archivos Analyze (.hdr y .img) juntos.`
      );
    }
  }
  for (const [, imgFile] of imgMap.entries()) {
    result.warnings.push(
      `Falta el archivo de encabezado ".hdr" para "${imgFile.name}". Selecciona el par completo (.hdr + .img).`
    );
  }

  // NIfTI
  for (const file of niftiFiles) {
    try {
      result.volumes.push(await parseNiftiFile(file));
    } catch (err) {
      result.errors.push(err instanceof Error ? err.message : `Error al leer NIfTI "${file.name}".`);
    }
  }

  // MINC
  for (const file of mincFiles) {
    try {
      result.volumes.push(await parseMincFile(file));
    } catch (err) {
      result.errors.push(err instanceof Error ? err.message : `Error al leer MINC "${file.name}".`);
    }
  }

  // DICOM
  if (dicomFiles.length > 0) {
    try {
      const { volumes: vols, warnings: dicomWarnings } = await parseDicomFiles(dicomFiles);
      result.volumes.push(...vols);
      result.warnings.push(...dicomWarnings);
    } catch (err) {
      result.errors.push(err instanceof Error ? err.message : 'Error al leer archivos DICOM.');
    }
  }

  // TIFF
  if (tiffFiles.length > 0) {
    try {
      const vols = await parseTiffFiles(tiffFiles);
      result.volumes.push(...vols);
    } catch (err) {
      result.errors.push(err instanceof Error ? err.message : 'Error al leer archivos TIFF.');
    }
  }

  // PNG / JPG
  if (imageFiles.length > 0) {
    try {
      const vols = await parseImageFiles(imageFiles);
      result.volumes.push(...vols);
    } catch (err) {
      result.errors.push(err instanceof Error ? err.message : 'Error al leer imágenes PNG/JPG.');
    }
  }

  return result;
}
