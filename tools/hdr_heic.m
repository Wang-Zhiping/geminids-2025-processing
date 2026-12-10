// Raw float32 RGBA (extended linear sRGB, values > 1 = brighter than SDR white) -> 10-bit HEIC, BT.2100 PQ.
// usage: hdr_heic IN.raw WIDTH HEIGHT OUT.heic
// build: clang -fobjc-arc -O2 tools/hdr_heic.m -framework Foundation -framework CoreImage -framework CoreGraphics -framework ImageIO -o hdr_heic
#import <Foundation/Foundation.h>
#import <CoreImage/CoreImage.h>
#import <ImageIO/ImageIO.h>
int main(int argc, const char **argv) { @autoreleasepool {
    if (argc < 5) { fprintf(stderr, "usage: hdr_heic IN.raw W H OUT.heic\n"); return 2; }
    size_t w = atol(argv[2]), h = atol(argv[3]);
    NSData *d = [NSData dataWithContentsOfFile:@(argv[1]) options:NSDataReadingMappedAlways error:nil];
    if (d.length != w * h * 16) { fprintf(stderr, "size mismatch\n"); return 1; }
    CGColorSpaceRef lin = CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
    CGColorSpaceRef pq = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ);
    CIImage *img = [CIImage imageWithBitmapData:d bytesPerRow:w * 16 size:CGSizeMake(w, h) format:kCIFormatRGBAf colorSpace:lin];
    CIContext *ctx = [CIContext contextWithOptions:@{kCIContextWorkingColorSpace: (__bridge id)lin, kCIContextWorkingFormat: @(kCIFormatRGBAf)}];
    NSError *e = nil;
    BOOL ok = [ctx writeHEIF10RepresentationOfImage:img toURL:[NSURL fileURLWithPath:@(argv[4])] colorSpace:pq
                                            options:@{(__bridge NSString *)kCGImageDestinationLossyCompressionQuality: @0.95} error:&e];
    if (!ok) { fprintf(stderr, "%s\n", e.description.UTF8String); return 1; }
    printf("written %s\n", argv[4]); return 0; } }
