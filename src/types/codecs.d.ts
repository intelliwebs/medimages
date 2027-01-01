declare module '@cornerstonejs/codec-openjpeg/decodewasmjs' {
  export interface OpenJpegFrameInfo {
    width: number;
    height: number;
    bitsPerSample: number;
    componentCount: number;
    isSigned: boolean;
  }

  export interface OpenJpegDecoder {
    getEncodedBuffer(size: number): Uint8Array;
    getDecodedBuffer(): Uint8Array;
    getFrameInfo(): OpenJpegFrameInfo;
    decode(): void;
    delete?(): void;
  }

  export interface OpenJpegModule {
    J2KDecoder: new () => OpenJpegDecoder;
  }

  export default function initOpenJPEG(options?: {
    locateFile?: (file: string) => string;
    wasmBinary?: ArrayBuffer | Uint8Array;
  }): Promise<OpenJpegModule>;
}

declare module '@cornerstonejs/codec-openjpeg/decode' {
  import type { OpenJpegModule } from '@cornerstonejs/codec-openjpeg/decodewasmjs';
  export default function initOpenJPEGJS(options?: Record<string, unknown>): Promise<OpenJpegModule>;
}

declare module '@cornerstonejs/codec-openjpeg/decodewasm?url' {
  const url: string;
  export default url;
}

declare module 'jpeg-lossless-decoder-js' {
  export class Decoder {
    constructor();
    decode(
      buffer: ArrayBuffer | Uint8Array,
      byteOffset?: number,
      length?: number,
      outputBytesPerElement?: number
    ): ArrayBuffer;
  }
}
